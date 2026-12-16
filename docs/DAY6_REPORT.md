# Day 6 report: possession regain and context

Date: 2026-12-16 · Possession pipeline v2.9 · Day 4 split (seed 2026) unchanged · Bootstrap seed 2016 ·
Plan written before the analysis: [DAY6_PLAN.md](DAY6_PLAN.md) (commit `f244aae`) · Methodology:
[REGAIN_METHODOLOGY.md](REGAIN_METHODOLOGY.md). Numbers come from `scripts/run_regain_analysis.py`
(outputs in `data/processed/regains/`, git-ignored).

**Research question.** To what extent are open-play possession characteristics associated with the way
and the location in which possession is regained, after controlling for match context?

**Answer.** Mostly through *where*, very little through *how*. In 28,631 open-play possessions (380
matches), adding the regain third to Day 5's context model raises out-of-sample R² for path directness
from 0.004 to 0.078; adding the regain type as well brings it to 0.092 (validation matches; 0.079 on
the re-used Day 4 test matches). Possessions won in the attacking third are 0.30 less direct than those
won in the defensive third (adjusted, 95% interval −0.33 to −0.28), the middle third 0.13 less. Of the
types, only **goalkeeper** possessions stand apart (+0.18 vs ball recoveries); interceptions, tackles and
opponent errors differ from ball recoveries by at most 0.02, about 0.07 possession-level SDs. Two
caveats shape the reading: the regain third is the start third in 99.2% of possessions, and path
directness depends mechanically on how much pitch lies ahead, so the location association is largely
geometry rather than tactics. Team differences in directness (Day 5) are almost untouched by the regain
terms (team effects r = 0.97 with and without them). **Arsenal's regain profile is close to the
league's**; the one interval that does not overlap (fewer tackles/duels won, 10.4% vs 12.2%) is one of
nine descriptive comparisons. All findings are associations in one season of event data.

## 1. Audit summary (before the analysis)

* Start: main at `ff9089e`, 207 tests passing locally, Ruff clean. CI: Ubuntu passing, macOS job
  cancelled by GitHub ("job was not acquired") in the last runs; the CI policy question to the user is
  still open, and the CI policy was not changed.
* Day 5 artifacts (`data/processed/directness/`, `frozen_model.json`, `final_test_results.json`) kept
  unchanged; Day 6 reads Day 5's frozen winsor limits and writes only to `data/processed/regains/`.
* Gap found: the normalized events lacked `duel.type`, `goalkeeper.type` and the Ball Recovery
  `offensive` / `recovery_failure` flags. Added as `detail_type`, `ball_recovery_offensive`,
  `ball_recovery_failure` (events now 65 columns, pipeline 2.9; league reprocessed, 380 matches).
* League counts from the raw JSON that shaped the rules are in DAY6_PLAN.md (e.g. Interception
  Won 3,530 / Success In Play 1,956 / Lost In Play 2,135 / Lost Out 1,253; Ball Recovery 37,559 plus
  3,244 failures and 140 offensive).

## 2. Deviations from the plan

1. **From Keeper play pattern dropped from the goalkeeper rule** (manual inspection: StatsBomb gives it
   to the opponent's interception of a keeper's distribution too). Methodology §5.
2. **Evidence window limited to the previous and the current possession** (it had reached an earlier
   possession, e.g. an opponent's Dispossessed before their own goal kick). Methodology §5.
3. **Opponent-error location = the regaining team's first touch after the mistake**, not the
   opponent's touch (up to 30 yards apart). Methodology §4-5.
4. A possession with no earlier on-ball event in the period is `unknown`, not `same_team`.
5. **No interaction model**: the plan required ≥ 200 training possessions per type × third cell;
   goalkeeper possessions occur only in the defensive third (0 elsewhere) and attacking-third
   interceptions are 85 in the whole season.
6. The Arsenal-only model has **no opponent dummies** (with them, 43 of 1,000 bootstrap designs were
   full rank); `subset_effects` now refuses such a design.
7. Added sensitivity rows not in the plan: zones from the first own event and from the end of the
   previous possession.

Changes 1-3 were made after the first full run and before the reports; all numbers below come from the
final run.

## 3. Dataset and samples

| Category | All possessions | Open play | Analysis sample |
|---|---:|---:|---:|
| restart | 39,699 | 0 | 0 |
| ball_recovery | 16,110 | 16,110 | 15,517 |
| tackle_duel | 3,877 | 3,877 | 3,475 |
| interception | 3,471 | 3,471 | 3,277 |
| opponent_error | 3,196 | 3,196 | 2,979 |
| same_team | 2,910 | 2,910 | 2,118 |
| goalkeeper | 2,186 | 2,186 | 1,265 |
| loose_ball_other | 51 | 51 | 0 |
| unknown | 3 | 3 | 0 |
| **total** | **71,503** | **31,804** | **28,631** |

The analysis sample is Day 5's (open-play origin, ≥ 3 own events, ≥ 1 pass, path length > 0). Regain
third in the sample: defensive 16,309, middle 11,239, attacking 1,083. Location: no possession has a
missing regain location. Type and third are only weakly associated overall (Cramér's V 0.19), but
goalkeeper ↔ defensive third is complete. Split (Day 4 matches): train 228 matches / 17,242
possessions, validation 76 / 5,610, test 76 / 5,779.

## 4. Q1 - How reliably can regain types be identified?

* **Mechanically consistent:** every possession gets exactly one label with its evidence event; 18
  edge-case tests (restart vs turnover, same team, failed / successful interception, offensive /
  defensive recovery, duel without possession, missing location, period boundary, simultaneous events,
  window size, From Keeper, window across possessions) pass.
* **Manual reading** of sequences in every category found three rule problems, all fixed (§2). After the
  fixes the inspected examples read correctly (Methodology §5).
* **Definition sensitivity is small:** the broad definition (any interception / tackle outcome) changes
  325 open-play labels (1.0%): ball_recovery → interception 119, → tackle 73; opponent_error → tackle 92,
  → interception 14; tackle_duel → interception 27. Model results are unchanged (§8).
* **Limits:** labels follow StatsBomb's coding, without video. `unknown` is nearly empty because
  StatsBomb records a Ball Recovery or Recovery pass at almost every change of possession, so the
  biggest category, `ball_recovery` (54%), is the least specific ("collected a loose ball"). Rules can be
  stated and reproduced; their tactical precision cannot be measured here.

## 5. Descriptive results (full season, raw means, 95% match-bootstrap intervals)

**By type** (figure `regains_directness_by_type.png`):

| Type | n | Path directness | Net progression (yd) | Shot in possession | Median passes / s |
|---|---:|---|---:|---:|---|
| goalkeeper | 1,265 | 0.605 (0.590-0.622) | 69.9 | 9.7% | 3 / 19.7 |
| ball_recovery | 15,517 | 0.361 (0.355-0.366) | 44.4 | 12.4% | 4 / 15.6 |
| interception | 3,277 | 0.357 (0.347-0.366) | 41.1 | 13.7% | 4 / 13.9 |
| tackle_duel | 3,475 | 0.340 (0.330-0.349) | 40.7 | 14.2% | 4 / 14.6 |
| opponent_error | 2,979 | 0.336 (0.325-0.347) | 41.1 | 13.9% | 4 / 15.1 |
| same_team | 2,118 | 0.286 (0.263-0.309) | 19.8 | 6.2% | 1 / 2.1 |

**By third** (figures `regains_directness_by_zone.png`, `regains_heatmap_league.png`):

| Regain third | n | Path directness | Net progression | Vertical speed (yd/s) | Shot |
|---|---:|---|---:|---:|---:|
| defensive | 16,309 | 0.430 (0.426-0.435) | 53.6 | 3.65 | 10.5% |
| middle | 11,239 | 0.283 (0.276-0.289) | 29.9 | 2.46 | 13.8% |
| attacking | 1,083 | 0.110 (0.091-0.132) | 6.3 | 0.97 | 25.4% |

Within a third the channel matters little (defensive: left 0.39, centre 0.47, right 0.40; the centre
cell contains the goalkeeper possessions). In the type × third grid (`regains_type_by_zone.png`) the
third gradient appears in every type (e.g. tackle 0.40 / 0.28 / 0.13), and types differ by ≤ 0.03
within the defensive and middle thirds, apart from goalkeeper and same_team.

**By game state and venue:** differences are small. Type × game state: the largest within-type gap is
ball_recovery leading 0.372 (0.361-0.383) vs level 0.355 (0.348-0.363). Third × game state: defensive
leading 0.446 vs level 0.426. Type × home: same_team home 0.313 vs away 0.263, other types within 0.02.
None of these was tested for multiplicity; they are descriptions.

Attacking-third regains are less *direct* but more *dangerous* in this sample: a quarter contain a shot.
Directness measures the share of ball movement toward goal, not threat.

## 6. Models (training → validation; figure `regains_model_comparison.png`)

| Model | Train R² | Validation R² | Gain over baseline (95% interval) | Columns | Condition no. |
|---|---:|---:|---|---:|---:|
| Day 5 baseline | 0.015 | 0.004 | - | 49 | 10.2 |
| + regain type | 0.047 | 0.033 | 0.029 (0.020-0.038) | 54 | 10.4 |
| + regain third | 0.090 | 0.078 | 0.075 (0.061-0.089) | 51 | 10.8 |
| + type + third | 0.105 | 0.092 | 0.088 (0.072-0.104) | 56 | 10.9 |

The chosen form (type + third, no interaction) was fixed on validation and then scored once on the 76
**re-used** Day 4 test matches: baseline R² 0.004, extended 0.079, gain 0.075 (0.059-0.090). This agrees
with validation but is not a confirmation (§9).

Extended model coefficients (training, 1,000 match-bootstrap resamples, 0 rank-deficient), relative to
ball_recovery in the defensive third:

| Term | Estimate (95% interval) |
|---|---|
| goalkeeper | +0.180 (0.158 to 0.199) |
| interception | +0.002 (−0.012 to 0.016) |
| opponent_error | −0.013 (−0.028 to 0.002) |
| tackle_duel | −0.023 (−0.036 to −0.010) |
| same_team | −0.024 (−0.051 to 0.006) |
| middle third | −0.133 (−0.142 to −0.124) |
| attacking third | −0.305 (−0.335 to −0.278) |

Secondary outcomes (training, same model) show the same structure: attacking third vs defensive
−3.07 yd/s vertical speed, −43.0 yd net progression, −0.16 forward-pass ratio; goalkeeper +1.24 yd/s,
+16.4 yd, +0.10. Tackle/duel possessions are slightly slower than ball recoveries (−0.28 yd/s, interval −0.38 to
−0.19) and have fewer passes (−0.37); interception possessions end 1.2 s sooner. These are small next to the location terms.

## 7. Q2-Q4 - Types, location, added value

**Q2. Which regain types are associated with more direct possessions?** Goalkeeper possessions, clearly
(+0.18 adjusted, the largest type term; raw 0.605 vs 0.361), but they all start deep and often with a
long distribution, so this partly restates "keeper possession". Among outfield regains the differences
are small: tackles/duels −0.023 vs ball recoveries (interval excludes zero), opponent errors −0.013
(includes zero), interceptions +0.002. A reading "interceptions lead to faster attacks" is not supported
by path directness or vertical speed here.

**Q3. Does location matter beyond type?** Yes, more than type: the third alone gives 2.6 times the
out-of-sample gain of the type alone, and the third terms barely change when type is added (attacking
−0.30, middle −0.13, nearly identical in every leave-one-team-out fit: −0.316 to −0.296, −0.136 to
−0.131). But the location measured is in effect the start location (99.2% same third; the model with the
first own event's third gives the same gain, 0.089), and path directness is bounded by the space in front
of the start (Day 5: path directness vs start x −0.34). This is mostly geometry: a possession that starts
30 yards from goal cannot gain 60 yards. It is not evidence about how teams play after high regains.

**Q4. Added value beyond Day 5?** For *predicting* a possession's directness, yes: validation R²
0.004 → 0.092. For Day 5's *team* question, almost none: team effects with and without regain terms
correlate 0.974, their spread shrinks slightly (SD 0.028 → 0.026), and Arsenal's effect stays at −0.012
(−0.0127 → −0.0122). Regain context does shrink some context coefficients (numbers up −0.060 → −0.025,
numbers down +0.034 → +0.010, trailing −0.022 → −0.011), consistent with part of those associations
running through where possessions start; this is an association, not a mediation analysis. 91% of the
variance in path directness remains unexplained.

## 8. Sensitivity (training → validation, 300 resamples; `sensitivity_validation.csv`)

| Variant | Validation R² gain (95% interval) |
|---|---|
| primary (type + third) | 0.088 (0.072-0.104) |
| broad regain definition | 0.088 (0.073-0.104) |
| exclude same_team / unknown starts | 0.080 (0.065-0.097) |
| zones in quarters (30/60/90) | 0.097 (0.083-0.111) |
| zones in halves | 0.068 (0.055-0.081) |
| zone = third of the first own event | 0.089 (0.074-0.106) |
| zone = third where the previous possession ended | 0.083 (0.069-0.098) |
| defensive-third regains only (type terms) | 0.035 (0.022-0.050) |
| attacking-third regains only (type terms; 209 validation possessions) | 0.081 (0.030-0.120) |
| restart possessions added as a category | 0.247 (0.232-0.262) |
| minimum group 300 (drops nothing) | 0.088 |
| outcome vertical speed | 0.082 (0.065-0.100) |
| outcome forward-pass ratio | 0.044 (0.035-0.055) |
| outcome net progression | 0.243 (0.222-0.265) |
| drop the 10% of matches with most possessions | 0.090 (0.072-0.108) |
| leave one team out (training coefficients) | attacking −0.316 to −0.296, middle −0.136 to −0.131 |

Stable everywhere: the sign and size of the location gradient and the goalkeeper term. The gain grows
with a finer location (quarters) and falls with a coarser one (halves), as expected if location carries
it. In the attacking-third-only subset the baseline itself is negative (R² −0.08 on 209 possessions), so
that row is unstable. With restart possessions included the gain jumps (0.25) because restart type
(goal kick, corner, throw-in) separates directness strongly; that is a different question from open-play
regains. Net progression gains most because it is the most location-bound outcome.

## 9. Split history and what counts as confirmed

The Day 4 test matches were used on Day 4 (clustering evaluation, test stage run 4 times) and Day 5
(directness confirmation, 3 runs, plus full-season description). Day 6 chose the model form on training
→ validation only, then evaluated once on the test matches, **labelled as re-used**. Nothing in Day 6 is
confirmatory. Day 5's frozen results and their interpretation are unchanged. A clean confirmation needs
data never analysed, for example another season of StatsBomb Open Data with whole-league coverage;
proposed in §13, not done.

## 10. Q5 - Arsenal vs the league (descriptive; figures `regains_arsenal_vs_league.png`, `regains_heatmap_arsenal.png`, `regains_match_variation.png`)

Shares of the analysis sample (Arsenal 1,538 possessions, 38 matches; other 19 teams):

| | Arsenal | Other teams | Intervals overlap |
|---|---|---|---|
| ball recovery | 53.1% (48.7-57.4) | 54.3% | yes |
| interception | 14.0% (10.7-17.5) | 11.3% | yes |
| tackle / duel won | 10.4% (9.2-11.8) | 12.2% (11.8-12.7) | **no** |
| opponent error | 9.2% | 10.5% | yes |
| goalkeeper | 4.4% | 4.4% | yes |
| same team | 8.8% | 7.3% | yes |
| defensive / middle / attacking third | 57.8 / 38.1 / 4.1% | 56.9 / 39.3 / 3.8% | yes (all) |

* **Where Arsenal regain:** like the league; the heatmap concentrates in the defensive third's
  half-spaces and in front of the keeper. Arsenal are mid-table (11th lowest of 20) in the mean share of possessions
  regained in the attacking third (3.7%; league range 2.5% Newcastle to 5.2% Manchester City).
* **Directness after high vs low regains:** defensive third 0.412 (0.393-0.430) vs league 0.430;
  middle 0.278 (0.257-0.298) vs 0.283; attacking 63 possessions (too few for an interval). Arsenal-only
  model (type, third, game state, minute, home; 1,000 resamples): attacking −0.31 (−0.39 to −0.24),
  middle −0.12 (−0.15 to −0.10), the league pattern.
* **Type after location:** goalkeeper +0.14 (0.08 to 0.21); interception +0.03, opponent error +0.00,
  tackle −0.00, all intervals including zero.
* **Game state:** after defensive-third regains, leading 0.444 (0.416-0.470) vs level 0.389
  (0.362-0.414); in the model, leading +0.040 (0.008 to 0.070). Trailing cells in the attacking third
  are tiny (10 possessions).
* **Match to match:** Arsenal's share of possessions regained in the attacking third ranges from 0 (13 of
  38 matches) to 24% (median 2.5%). Across the league the team-match SD is 0.036 against a between-team
  SD of team means of 0.006: the spread is mostly between matches, not teams.

Nine shares were compared without multiplicity correction; one interval pair failing to overlap is what
chance alone would often produce.

## 11. Q6 - Robust vs uncertain

**Robust (every sensitivity row, leave-one-team-out, validation and the re-used test agree):**
possessions that start deeper are more direct, by about 0.13 per third; goalkeeper possessions are the
most direct; regain context adds roughly 0.07-0.09 out-of-sample R² for path directness over Day 5's
context model; team differences in directness are not explained by regain type or location.

**Uncertain:** whether the location gradient reflects anything beyond pitch geometry (no
geometry-neutral outcome was defined); the small outfield type differences (tackle −0.02); all game-state
and home/away contrasts; everything Arsenal-specific beyond "close to the league"; the attacking-third
subsets (≈ 1,000 possessions in a season, ≈ 200 in validation).

## 12. Q7 - Limitations

* Labels inherit StatsBomb's event coding; no video validation; `ball_recovery` is broad and the window
  size (5 events) is a choice (window-size behaviour is tested, not tuned).
* Regain location ≈ start location; path directness is partly determined by start location.
* Goalkeeper possessions are confined to the defensive third: type and location cannot be separated for
  them, and no interaction was estimable.
* OLS, additive terms, one season, one league; match dependence handled by bootstrap only. R² stays
  below 0.10.
* The test matches are re-used for the third time; no result here is confirmatory.
* "Direct" is not "good": attacking-third regains are least direct and most often end in a shot.

## 13. Engineering

* New: `analytics/regains.py`, `analytics/regain_context.py`, `analytics/regain_analysis.py`,
  `visualization/regains.py`, `scripts/run_regain_analysis.py`, `tests/test_regains.py` (18),
  `tests/test_regain_context.py` (3), `tests/test_regain_analysis.py` (8), `docs/DAY6_PLAN.md`,
  `docs/REGAIN_METHODOLOGY.md`, this report. Changed: `data/loader.py` (3 event columns),
  `pipeline/season.py` (v2.9), `scripts/export_docs_images.py` (8 regain figures in `docs/images/`).
* Tests: 236 passed locally (207 before Day 6 + 29 new), Ruff clean, Python 3.11; a fresh clone with no
  data: 234 passed, 2 skipped (the two real-match integration tests need cached data).
* **CI (GitHub Actions), status on 2026-12-16:** Ubuntu passed on all four Day 6 code commits. macOS
  (Apple Silicon) **passed** on `fe504f2` (regain modules and tests) and was **cancelled** by GitHub
  ("job was not acquired") on `2a1dbe5`, `91b977a` and `f90053c`, so those three workflow runs show
  *failure*. The final Day 6 code (`91b977a` onwards) is therefore verified on Linux; on macOS only the
  earlier `fe504f2` state was tested. The CI policy (macOS per push vs manual/scheduled) still awaits the
  user's decision and was not changed.
* Run: about 9 minutes (classification of 71,503 possessions about 6, cached in
  `data/processed/regains/regains.parquet` and rebuilt whenever `regains.py` or the pipeline version
  changes); peak memory 1.2 GB.

## 14. Reproduce

```bash
python scripts/process_season.py --all-teams     # pipeline 2.9
python scripts/run_directness_analysis.py --stage develop   # Day 5 frozen limits, if not present
python scripts/run_regain_analysis.py
python scripts/export_docs_images.py
```

## 15. Recommended Day 7 objective

Day 6 shows that, with event data, "how and where the ball was won" mainly tells us where the possession
starts, and that the location effect on directness is hard to separate from pitch geometry. Two next
steps follow. (1) Define a **geometry-neutral** outcome (progression relative to the maximum available
from the start, or a comparison with possessions starting in the same zone) and re-ask whether regain
type or team matter once start position is fully conditioned on. (2) Obtain a **clean confirmation set**:
run the frozen Day 5 and Day 6 specifications unchanged on another whole-league StatsBomb Open Data
season, the first test data in the project that no decision has touched.
