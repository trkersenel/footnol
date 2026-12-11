# Season analytics (Team & Player Intelligence v1)

How season-level numbers are produced, and the methodological choices behind them.
Code: `footnol.pipeline.season` (processing), `footnol.analytics.season` (metrics),
`scripts/season_report.py` (report), `scripts/validate_season.py` (independent cross-check).

## 1. Pipeline

```
metadata (matches/2/27.json) ──► select matches (team or whole season)
        │                                  │  one match at a time
        ▼                                  ▼
raw JSON cache (never modified) ──► normalise ─► validate ─► metrics ─► possessions
                                                     │ goals = official score?
                                                     ▼
                               per-match Parquet tables + manifest (written last)
                                                     ▼
                         match_summary.csv  ·  season report  ·  league baseline
```

| Property | How it is guaranteed |
|---|---|
| Only required files | matches come from metadata; only their events/lineups are fetched |
| Raw JSON preserved | the downloader writes each file once; processing only reads |
| Memory | one match (~3.5k events) at a time; season metrics read small per-match tables |
| Resumable | per-file download cache (`.part` files are discarded and refetched); per-match manifests |
| Idempotent | outputs are per-match files written atomically and **overwritten**, never appended; a match is skipped only if its manifest, all outputs, the raw file sizes and `PIPELINE_VERSION` match. Verified: second run of 38 matches = 38 skipped in 0.4 s, files byte-identical, 38 unique summary rows |
| Failures visible | validation errors or goal mismatches mark the match `failed` with the reason; no manifest is written, so it is retried next run and reported by `check_coverage` |

**Format: Parquet (via `pyarrow`) instead of CSV.** Tested on match 3754217: every column's dtype
survives the round-trip (nullable integers, booleans, list columns), all derived tables are identical
after reloading, and the file is 456 KB vs 1.3 MB as CSV (3.1 MB raw JSON). CSV would turn nullable
integers into floats and blur missing values versus zero, which matters for this project. `match_summary.csv`
stays CSV because it is small and meant to be read by people.

## 2. Team metrics

| Metric | Definition |
|---|---|
| matches, wins, draws, losses, points | from **official** scores in metadata |
| goals for / against, goal difference | official scores; each match's event-derived goals (shots with outcome Goal + `Own Goal For`, periods 1-4) must be equal or processing fails |
| shots, shots on target, xG, npxG | sums over matches (definitions: `DATA_DICTIONARY.md` §5); xG against = opponents' xG |
| passes, completed, completion % | season completion = Σ completed / Σ attempts (not the mean of match percentages) |
| average possession | **unweighted mean of per-match estimates**, two methods (pass share, possession-chain time share). Neither is official possession |
| per-match rates | totals / matches processed for that team |

**Validation (Arsenal 2015/16):** 38/38 matches processed, goals reconciled in all 38; passes,
completed passes, shots and xG equal `mplsoccer.Sbopen` (an independent parser) in **76/76**
team-match rows. Reconstructed record: W20 D11 L7, GF 65, GA 36, 71 points.

## 3. Player metrics and per-90

**Minutes played** come from events (Day 1 decision, because lineup spells are wrong after red cards):

| Situation | Rule |
|---|---|
| Starter | on from kick-off (`Starting XI` event) |
| Substitute | on at the `Substitution` event that names him as replacement |
| Substituted off | off at that `Substitution` event |
| Red card / second yellow | off at the card event (`Foul Committed` or `Bad Behaviour`) |
| Permanent `Player Off` | off at that event |
| Extra time | periods 3-4 are included like any other period; the penalty shootout (period 5) is not |
| End | last event of the last played period, on the monotonic period clock |
| Missing lineup information (no `Starting XI` event) | minutes are **unknown (NaN)**, never 0 |

Minutes are **clock minutes including stoppage time** (a full match is ~94-99 minutes), so per-90 rates
are slightly *lower* than sources that cap matches at 90 minutes. This is consistent across players and
teams, which is what comparisons need.

| Metric | Definition |
|---|---|
| appearances | matches with minutes > 0 (unused substitutes have no events and no minutes, so they are not counted) |
| goals, assists, shots, xG, passes, completed, key passes | season sums (definitions in `DATA_DICTIONARY.md`) |
| `<metric>_per90` | metric / minutes x 90. **NaN** (not 0) when minutes are 0 or unknown for any of the player's matches |
| `meets_min_minutes` | minutes ≥ 900 (10 full matches); rates below this are shown but should not be ranked |
| `matches_minutes_unknown` | count of matches whose minutes could not be derived |

## 4. League baseline

* **Comparison group:** all 20 teams of Premier League 2015/16, each over **all** its processed matches.
  The report builds the baseline only when all 380 matches are processed (checked against metadata).
* **Normalisation:** teams are compared on per-match rates (or ratios such as completion %), never on totals.
* **Percentile:** share of the *other* 19 teams the team is strictly better than; `rank` 1 = best.
  For goals/xG/shots *against*, lower is better.
* Possession style indicators (possessions per match, share reaching the final third, share ending in a
  shot, xG per possession, passes and duration per possession, share of counters) are compared the same way.

## 5. Limitations

* One season, ten years old; the open data is curated.
* Per-90 rates for low-minute players are noisy, hence the threshold flag.
* Possession percentages are estimates; the two methods differ by a few points.
* League percentiles describe 2015/16 only; they are not a measure of quality across seasons.
