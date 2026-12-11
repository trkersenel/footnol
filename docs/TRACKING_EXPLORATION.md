# Tracking data exploration: Metrica Sports sample data

**Status:** Day 1, exploration only. Metrica data is **not** integrated with StatsBomb data
and must not be: the sample games are anonymised and are not the same matches.

Reproduce: `python scripts/metrica_exploration.py` (downloads ~66 MB once into
`data/raw/metrica/`, writes `data/processed/reports/metrica_summary.md` and one heatmap).

## 1. What the repository contains

Source: <https://github.com/metrica-sports/sample-data> (file list checked against the repo tree).

| Game | Format | Files |
|---|---|---|
| Sample_Game_1 | Metrica CSV | `RawEventsData.csv`, `RawTrackingData_Home_Team.csv`, `RawTrackingData_Away_Team.csv` |
| Sample_Game_2 | Metrica CSV | same three files |
| Sample_Game_3 | EPTS / FIFA | `events.json`, `metadata.xml`, `tracking.txt` (the README recommends `kloppy`) |

Day 1 uses **Sample Game 1 only**. Its README states that the data is anonymised, coordinates
run from 0 to 1 with (0, 0) top-left, the pitch is 105 x 68 m, and tracking and events are
synchronised. Every one of these claims was checked against the files (section 3).

## 2. File structure (Sample Game 1)

**Tracking CSV** (one per team, ~33 MB each)

```
,,,Home,,Home,,...,,          <- row 1: team label per player column pair
,,,11,,1,,2,...,,             <- row 2: shirt number
Period,Frame,Time [s],Player11,,Player1,,...,Ball,   <- row 3: names (x column named, y column blank)
1,1,0.04,0.00082,0.48238,0.32648,0.65322,...,0.45472,0.38709
```

* **Player identifiers:** `Player<N>`, shirt number N; no names, no positions, no teams (Home/Away).
  14 player column pairs per team: 11 starters + 3 substitutes.
* **Frame timestamps:** `Frame` (1..145,006) and `Time [s]` advancing by exactly 0.04 s, i.e. **25 Hz**.
  Home and away files contain identical frames.
* **Ball coordinates:** the last column pair (`Ball`).
* **Coordinate dimensions:** normalised x, y in [0, 1]; origin top-left; multiply by 105 / 68 for metres.
* **Missing values:** a player is `NaN` while not on the pitch (unused or substituted). The ball is
  `NaN` in 39.1% of frames. We have not yet verified whether that matches dead-ball time.

**Events CSV** (1,745 rows): `Team, Type, Subtype, Period, Start Frame, Start Time [s], End Frame,
End Time [s], From, To, Start X, Start Y, End X, End Y`. Types: PASS 799, RECOVERY 278,
BALL LOST 257, CHALLENGE 233, SET PIECE 77, BALL OUT 51, SHOT 24, FAULT RECEIVED 22, CARD 4.

## 3. Verified facts (from `scripts/metrica_exploration.py`)

| Check | Result |
|---|---|
| Frame rate | 0.04 s between all 145,005 consecutive frames, so 25 Hz |
| Period lengths | P1 47.5 min, P2 49.2 min |
| Coordinate range | -0.050 to 1.060: players are sometimes tracked just off the pitch |
| Attacking direction | Home attacks left->right in P1 and right->left in P2: teams **switch ends**, so coordinates are *not* direction-normalised (unlike StatsBomb) |
| Goalkeepers (inferred) | Home_11, Away_25 (furthest from halfway in P1) |
| Substitutions visible in tracking | e.g. Home_1 tracked for only 46,706 frames; Home_12/13/14 appear later |
| **Event-tracking sync** | `Start Time [s] == Start Frame / 25` for every located event; the event start location is a **median 0.39 m** (90th pct 1.59 m, n = 1,650) from the tracked ball at that frame, so the two sources really are synchronised |

## 4. First tracking output

![Tracking heatmap](../data/processed/visualizations/tracking_heatmap_metrica_game1_home_7.png)

`data/processed/visualizations/tracking_heatmap_metrica_game1_home_7.png` (generated, not committed).
The player was chosen by a documented rule: among Home outfield players tracked for every frame,
the one who is the source of the most Home events (Player 7, 99 events). The second half is rotated
180 degrees so the team always attacks left to right.

Unlike the StatsBomb heatmap (on-ball events only, ~140 points), this one uses **every frame the
player was on the pitch** (145,006 positions), including off-ball movement. That is the key difference
between event data and tracking data.

## 5. How tracking data can support FOOTNOL (future work)

| Capability | How, from this data | What it needs |
|---|---|---|
| **Continuous player heatmaps** | 2D histogram / KDE of a player's (x, y) over all frames (done above) | direction normalisation per half; filter by game state (in/out of possession via events) |
| **Player trajectories** | Ordered (x, y) per frame, then velocity = Δposition / 0.04 s, acceleration, distance covered, sprints | smoothing (e.g. Savitzky-Golay), outlier removal, metres conversion |
| **Team width and length** | Per frame: max - min of outfield y (width) and x (length) | goalkeeper detection (done), ball-in-play filter. First estimate: median length ~32 m, width ~40-41 m for the Home team with the ball in play |
| **Defensive compactness** | Area of the convex hull of outfield players; distance between defensive and midfield lines; team centroid vs ball | possession state from synced events; line detection (e.g. clustering x-positions) |
| **Spatial tactical analysis** | Pitch control / space occupation (Voronoi, Spearman-style pitch control), pressing intensity (defenders within r metres of the ball carrier), passing options | velocities, a pitch-control model, events for possession phases |

**Why this matters for the platform:** event data says *what happened on the ball*; tracking says
*where everyone was*. Pressing structures, build-up shapes and defensive transitions (the Tactical
Playbook module) are fundamentally about off-ball positions, so they need tracking data.

## 6. Limitations

* **Two (three) anonymised games** only: enough to build and test methods, not to describe any real team.
* Pitch dimensions are given by the README, not by the files.
* No player roles or names; roles would have to be inferred (e.g. from average positions).
* Ball missing in 39.1% of frames, cause not yet verified.
* **Never combine** these games with StatsBomb data: there is no shared match, so joins would produce
  fabricated statistics (project rule #4).
