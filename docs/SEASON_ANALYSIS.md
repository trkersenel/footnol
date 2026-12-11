# Season analysis: Arsenal, Premier League 2015/16

Team Intelligence v1, player per-90 metrics, league baseline and the first possession analysis.
Every number here was produced by the scripts listed in section 7 from **Hudl StatsBomb Open Data**.
They are descriptive statistics of one season: no causal claims.

## 1. Data source and coverage

| Item | Value | How it was obtained |
|---|---|---|
| Competition / season | Premier League 2015/16, `competition_id=2`, `season_id=27` | `competitions.json`, `matches/2/27.json` |
| Arsenal matches | **38 / 38 processed** | discovered from metadata (`team_matches`), `check_coverage` complete |
| League matches | **380 / 380 processed** | `process_season.py --all-teams`, `check_coverage` complete |
| Failed matches | 0 | event goals = official score in all 380; possession validation 0 errors |
| Independent cross-check | **76 / 76** Arsenal team-match rows identical to `mplsoccer.Sbopen` (passes, completed passes, shots, xG) | `scripts/validate_season.py` |
| Raw / processed size | 1.1 GB raw JSON (cache) · 193 MB processed Parquet · 2.5 MB feature table | `du` |

## 2. Pipeline guarantees

| Property | How it is guaranteed |
|---|---|
| Only required files | matches come from metadata; only their events/lineups are fetched |
| Raw JSON preserved | the downloader writes each file once; processing only reads |
| Memory | one match (~3.5k events) at a time; season metrics read small per-match tables |
| Resumable | per-file download cache (`.part` files discarded and refetched); per-match manifests. Tested for real: the league run was stopped at 135/380 and resumed (135 skipped, 245 processed) |
| Idempotent | per-match files written atomically and **overwritten**, never appended; skipped only if manifest, outputs, raw file sizes and `PIPELINE_VERSION` match. Second Arsenal run: 38/38 skipped in 0.4 s, files byte-identical, 38 unique summary rows |
| Failures visible | validation errors or goal mismatches mark a match `failed` with the reason; no manifest, so it is retried and reported |

**Parquet instead of CSV** (`pyarrow` added): tested on match 3754217, every dtype survives the
round-trip (nullable integers, booleans, list columns), all derived tables are identical after reloading,
and the file is 456 KB vs 1.3 MB as CSV (3.1 MB raw JSON). CSV turns nullable integers into floats and
blurs missing versus zero. `match_summary.csv` stays CSV because people read it.

## 3. Team Intelligence v1 (Arsenal)

Source: `team_match` tables (38 matches) + official scores from match metadata (`analytics.season`).

| Metric | Value | Definition |
|---|---|---|
| Matches | 38 | processed matches |
| W / D / L | 20 / 11 / 7 | official scores |
| Points | 71 (1.87 per match) | 3 / 1 / 0 |
| Goals for / against / difference | 65 / 36 / +29 | official scores; event goals equal them in every match |
| Shots / on target | 583 / 207 (15.34 / 5.45 per match) | `Shot` events, periods 1-4; on target = Goal, Saved, Saved To Post |
| xG / npxG / xG against | 65.08 / 63.52 / 33.58 | StatsBomb xG summed; npxG excludes penalties |
| xG per match / against per match | 1.71 / 0.88 | totals / 38 |
| Goals per match | 1.71 | 65 / 38 |
| Passes / completed / completion | 22,709 / 18,758 / 82.6% | completed = no `pass.outcome`; season ratio Σ completed / Σ attempts |
| Average possession (pass share) | 57.5% | mean of 38 per-match shares of pass attempts. **Estimate, not official** |
| Average possession (time share) | 55.7% | mean of per-match possession-chain time shares. **Estimate, not official** |

## 4. League baseline

Comparison group: **all 20 teams, each over all 38 of its matches** (380 matches). Teams are compared on
**per-match rates or ratios**, never totals. Percentile = share of the other 19 teams that Arsenal is
strictly better than (lower is better for "against" metrics); style metrics are labelled neutrally.

The reconstructed table reproduces the real 2015/16 standings (Leicester 81, Arsenal 71, Tottenham 70,
Manchester City 66, Manchester United 66, ..., Aston Villa 17), an end-to-end check of 380 matches.

| Arsenal metric | Value | League median | Rank (of 20) | Percentile |
|---|---|---|---|---|
| Points per match | 1.87 | 1.28 | 2 | 94.7 |
| Goals for per match | 1.71 | 1.28 | 4 | 78.9 |
| Goals against per match (lower better) | 0.95 | 1.34 | 3 | 84.2 |
| xG per match | 1.71 | 1.14 | 2 | 94.7 |
| xG against per match (lower better) | 0.88 | 1.31 | **1** | 100.0 |
| Shots per match | 15.34 | 12.57 | 4 | 84.2 |
| Shots against per match (lower better) | 12.00 | 13.42 | 6 | 73.7 |
| Pass completion % | 82.6 | 76.4 | **1** | 100.0 |
| Possession, pass share (estimate) | 57.5 | 49.4 | 2 | style |
| Possession, time share (estimate) | 55.7 | 50.3 | 3 | style |

Figure: `league_percentiles_arsenal_2_27.png`.

## 5. Player metrics and per-90

**Minutes basis** (event-derived; lineup spells are unreliable after red cards):

| Situation | Rule |
|---|---|
| Starter | on from kick-off (`Starting XI` event) |
| Substitute | on at the `Substitution` naming him as replacement |
| Substituted off / red card / second yellow / permanent `Player Off` | off at that event |
| Extra time | periods 3-4 counted; penalty shootout (period 5) not |
| End of match | last event of the last period, monotonic clock |
| Missing lineup information (no `Starting XI`) | minutes **unknown (NaN)**, never 0 (0 such Arsenal player-matches in 2015/16) |

Minutes are **clock minutes including stoppage time** (a full match is ~94-99), so per-90 values are slightly
lower than sources that cap matches at 90. Per-90 = value / minutes x 90, **NaN** if minutes are 0 or unknown.
`meets_min_minutes`: ≥ 900 minutes (16 of Arsenal's 25 players).

Top Arsenal players by xG per 90 (≥ 900 minutes). Source: `players_season_arsenal_2_27.csv`.

| Player | Minutes | Goals | xG | Goals/90 | xG/90 | Shots/90 | Passes/90 | Assists | Key passes |
|---|---|---|---|---|---|---|---|---|---|
| Olivier Giroud | 2,596 | 16 | 13.01 | 0.55 | 0.45 | 3.57 | 28.6 | 6 | 26 |
| Theo Walcott | 1,459 | 5 | 6.71 | 0.31 | 0.41 | 2.84 | 20.5 | 2 | 13 |
| Alexis Sánchez | 2,574 | 13 | 11.27 | 0.45 | 0.39 | 3.88 | 52.0 | 4 | 53 |
| Aaron Ramsey | 2,795 | 5 | 7.37 | 0.16 | 0.24 | 2.16 | 70.7 | 4 | 34 |
| Joel Campbell | 931 | 3 | 1.77 | 0.29 | 0.17 | 1.93 | 33.8 | 2 | 11 |
| Mesut Özil | 3,201 | 6 | 5.97 | 0.17 | 0.17 | 1.38 | 70.6 | 19 | 123 |

Definitions: assists = `pass.goal_assist`, key passes = `pass.shot_assist` (shot did not score), appearances =
matches with minutes > 0. Full table: `data/processed/reports/season_arsenal_2_27.md`.

## 6. First possession analysis (Arsenal)

Possessions per `docs/POSSESSION_METHODOLOGY.md`. n = **3,555** Arsenal possessions in 38 matches; league
context n = 71,503 possessions in 380 matches. Full report: `possession_analysis_arsenal.md`.

| # | Question | Definition | Sample | Actual result | Limitation |
|---|---|---|---|---|---|
| 1 | Possessions per match | chains with ≥ 1 own on-ball action | 3,555 / 38 matches | mean **93.6** (sd 10.5, range 77-133); league team-match mean 94.1 | counts chains, not changes of team |
| 2 | Where possessions begin | third of first own event (x < 40 / < 80 / ≥ 80) | 3,555 | defensive **45.8%**, middle 35.6%, attacking 18.6% (league 44.8 / 35.7 / 19.5) | restarts fix start locations by rule |
| 3 | Defensive → attacking third | starts in defensive third and ball path reaches x ≥ 80 | 1,629 (league 32,022) | **52.2%** reach it, 9.6% end in a shot (league 47.9%, 7.7%) | one long ball counts as reaching it |
| 4 | Passes per possession | own pass attempts | 3,555 | median **4**, mean 6.07; 0 passes 4.2%, ≥ 10 passes 19.9% (league median 3, mean 4.78) | strongly right-skewed |
| 5 | Duration | first → last non-admin event, monotonic clock | 3,555 | median **13.6 s**, mean 20.2 s, p90 47.2 s (league 11.3 / 16.8 s) | includes in-chain stoppages |
| 6 | Possessions ending with shots | ≥ 1 own shot | 522 of 3,555 | **14.7%** (league 12.5%); by start third 157 / 179 / 186 (def / mid / att) | 5 Arsenal shots sit in opponents' chains (quick transitions) |
| 7 | Possessions with goals | own shot Goal or `Own Goal For` | 65 | 65 (1.8%); start third 17 / 28 / 20; origins Regular Play 30, Free Kick 13, Throw In 9, Corner 7; median 5 passes, 16.9 s | n = 65: splits are anecdotal |
| 8 | Attacking sequences with vs without a shot | reach attacking third; success = own shot | 2,412 (521 / 1,891) | medians, shot vs no shot: start x **60.3 vs 54.8**, max x 112.2 vs 105.2, passes 6 vs 5, duration 20.5 vs 18.9 s, width 47.3 vs 47.2, forward-pass ratio 0.62 vs 0.67, players 5 vs 5 | descriptive; max x partly *is* the outcome; no significance test |

**Reading these honestly.** Relative to the league, Arsenal's possessions are longer (more passes, more time)
and reach the attacking third and end in a shot more often. Within Arsenal's attacking sequences, those ending
in a shot started further upfield; width and the number of players involved hardly differ. These are
associations in one season: they do not say *why* shots happened.

Figures (all with n, axis labels, StatsBomb attribution and logo), in `data/processed/visualizations/`:
`possession_start_zones_arsenal.png`, `possession_duration_arsenal.png`, `possession_pass_count_arsenal.png`,
`possession_progression_arsenal.png`, `attacking_sequences_shot_vs_no_shot_arsenal.png`.

## 7. Reproducibility

```bash
python scripts/process_season.py                 # Arsenal's 38 matches (idempotent)
python scripts/process_season.py --all-teams     # all 380 (league baseline), ~1.1 GB raw once
python scripts/validate_season.py                # mplsoccer cross-check (downloads events again)
python scripts/season_report.py                  # sections 3-5
python scripts/possession_analysis.py            # section 6 + figures
python scripts/build_features.py                 # feature dataset for pattern discovery
```

## 8. Limitations

* One season, ten years old; the open data is curated.
* Possession percentages are event-based estimates (two methods differ by ~2 points for Arsenal).
* Per-90 rates for low-minute players are noisy (threshold flag); minutes include stoppage time.
* League percentiles describe 2015/16 only, not quality across seasons.
* Event data sees only the ball; no off-ball structure (tracking would be needed).
