# Cluster interpretation (Day 3)

K-Means, k = 5, feature set A_style (`docs/CLUSTERING_METHODOLOGY.md`). Clusters are numbered **C1-C5 by
size on training matches** (C1 largest). Unless stated otherwise, numbers are from the **114 held-out
matches (18,797 possessions)**, labelled by the model fitted on the 266 training matches.
Shot, goal and final-third rates were never model inputs.

**Read this first.** These five groups are a reproducible way of *partitioning* possessions, not five
natural types: separation is weak (silhouette 0.19 vs 0.12 for structure-free data), Ward agrees with
K-Means only at ARI 0.38, and without restarts the partition is not stable (`DAY3_REPORT.md` §7-10).
The descriptions below are names for measured profiles, not tactics, and none of them implies intent.

## 1. Profiles

| | C1 | C2 | C3 | C4 | C5 |
|---|---|---|---|---|---|
| possessions (held-out) | 6,766 | 4,739 | 3,440 | 1,918 | 1,934 |
| share | 36.0% | 25.2% | 18.3% | 10.2% | 10.3% |
| median passes / mean passes | 9 / 10.1 | 3 / 3.3 | 3 / 2.9 | 2 / 1.8 | 2 / 2.6 |
| median duration (s) | 29.8 | 12.2 | 6.9 | 5.0 | 6.6 |
| players involved (mean) | 7.0 | 4.1 | 3.3 | 2.9 | 3.3 |
| mean start x / end x | 50.1 / 88.5 | 26.8 / 81.5 | 60.2 / 78.3 | 29.9 / 76.8 | 99.2 / 85.5 |
| forward ball-path distance (yd) | 105.9 | 70.8 | 30.4 | 54.2 | 13.6 |
| net progression in x (yd) | 38.3 | 54.6 | 18.1 | 46.9 | −13.7 |
| mean pass length (yd) | 20.6 | 28.8 | 14.1 | 39.1 | 25.0 |
| forward-pass ratio | 0.57 | 0.83 | 0.75 | 0.93 | 0.27 |
| central-channel share | 0.31 | 0.41 | 0.07 | 0.32 | 0.38 |
| carry share | 0.44 | 0.45 | 0.42 | 0.02 | 0.29 |
| tempo (forward yd/s) | 3.2 | 5.9 | 4.1 | 10.9 | 1.2 |
| entered the final third (from outside) | 80.6% | 60.2% | 37.3% | 44.3% | 16.8% |
| possession with a shot | 16.1% | 11.2% | 6.0% | 5.8% | 29.3% |
| possession with a goal | 1.7% | 1.4% | 0.6% | 0.8% | 2.7% |
| started from a restart (held-out) | 51.2% | 34.2% | 52.2% | 87.5% | 83.1% |
| main start types (all matches) | Regular Play 46%, Throw In 27% | Regular Play 54%, Goal Kick 14%, Free Kick 11% | Throw In 45%, Regular Play 45% | Goal Kick 32%, Free Kick 27%, Throw In 27% | Corner 45%, Throw In 30% |

All held-out averages: median 4 passes, start x 49, end x 83, 13.3% with a shot, 57% entered the final third.
Training vs held-out: shares differ by at most 1.5 points, shot rates by at most 0.9 points.

What separates them (cluster mean of each input in training-SD units, held-out matches; figure
`clusters_input_profile.png`): C1 n_passes +1.06; C2 start_x −0.68, tempo +0.52, forward ratio +0.55;
C3 pass length −1.01, central share −0.91; C4 carry share −2.04, tempo +1.37, pass length +1.01;
C5 start_x +1.50, tempo −1.62, forward ratio −1.58. Variance explained (η²): n_passes 0.61, tempo 0.56,
carry share 0.55, forward-pass ratio 0.50, start x 0.40, pass length 0.37, central share 0.21.

## 2. Descriptions the profiles support, with alternatives

| Cluster | Supported description (observable) | Not supported / alternative readings |
|---|---|---|
| **C1** | **Long, multi-player possessions**: 3x the passes and players of any other cluster, lowest forward-pass ratio outside C5, short-to-medium passes; most reach the final third. | Not necessarily "patient build-up": starts anywhere (mean x 50), half begin from restarts. Long possessions also follow from game state (a leading team keeping the ball) and from the opponent's choice to defend deep; event data cannot separate these. |
| **C2** | **Short, forward-oriented progression from the own half**: deepest mean start of all clusters (x 27), 3 passes, high forward ratio, medium-long passes, highest central share. | "Vertical build-up" is plausible but 34% are restarts (goal kicks, free kicks). Whether the ball went forward by choice or under pressure is not observable. |
| **C3** | **Short, wide sequences**: almost no actions in the central channel (7%), shortest passes (14 yd), mid-pitch start; 45% throw-ins. | Largely the throw-in situation itself (short passes near the touchline) rather than a chosen "wide attack". |
| **C4** | **Direct long balls from deep restarts**: 2 passes, 39-yd passes, practically no carries, highest tempo, 93% forward passes; 87.5% restarts (goal kicks, free kicks, throw-ins). | A restart type more than an open-play style. Not "counter-attacks": only 1% are labelled From Counter. |
| **C5** | **Restarts in the attacking third**: starts at x 99 (45% corners, 30% throw-ins), ball moved sideways or back (forward ratio 0.27, net progression −14 yd); highest shot rate (29%). | The high shot rate follows mostly from the start location (start x alone predicts shots with AUC 0.65). Low "final-third entry" is an artefact: these possessions start inside it. |

Hypotheses (CLUSTERING_METHODOLOGY §2): **H1** direct vs patient is visible (C1 vs C2/C4: tempo, forward
ratio, pass count), but the most direct group is mostly restarts. **H2** central vs wide is the weakest
axis (η² 0.21); only C3 is distinctly wide. **H3** short vs long passing separates C3 (14 yd) from C4 (39 yd).
**H4** fast attacks: **no counter-attack cluster** (From Counter is at most 5% of any cluster) and quick
transitions are partly missing from possession data (Day 2: ~41% of quick high-regain shots sit in the
opponent's chain). **H5** build-up from deep: C2 and C4 both start at x 27-30 and differ in directness.
**H6** many players coincides with length (C1). **H7/H8** differ strongly between clusters but are
interpretation-only and partly explained by start location.

## 3. Representative possessions (held-out matches, closest to each centre)

Figure `clusters_representative_paths.png`; ids in `k5_representatives.csv`:

| Cluster | Match id / possession | Team | Start | Passes, duration | Ended |
|---|---|---|---|---|---|
| C1 | 3754102 / 180 | Norwich City (v Newcastle United) | Regular Play | 9, 31 s | shot, no goal |
| C1 | 3754003 / 27 | Liverpool (at Manchester United) | Free Kick | 9, 23 s | out of play |
| C1 | 3754204 / 158 | Aston Villa (v Sunderland) | Throw In | 9, 36 s | shot, no goal |
| C2 | 3754069 / 105 | Arsenal (v Newcastle United) | Throw In | 4, 18 s | out of play |
| C2 | 3754061 / 47 | Stoke City (at Chelsea) | Regular Play | 4, 17 s | other |
| C2 | 3754300 / 39 | Everton (v Watford) | Regular Play | 4, 20 s | turnover |
| C3 | 3754004 / 36 | AFC Bournemouth (v Norwich City) | Throw In | 3, 8 s | turnover |
| C3 | 3754206 / 91 | Newcastle United (v Manchester City) | Regular Play | 3, 9 s | out of play |
| C3 | 3754118 / 90 | Arsenal (v Watford) | Regular Play | 4, 16 s | shot, no goal |
| C4 | 3754323 / 62 | Norwich City (at West Ham United) | Free Kick | 2, 6 s | turnover |
| C4 | 3754100 / 58 | Newcastle United (v Sunderland) | Free Kick | 2, 7 s | turnover |
| C4 | 3753997 / 140 | Aston Villa (at West Ham United) | Free Kick | 2, 5 s | turnover |
| C5 | 3754170 / 26 | Newcastle United (v Crystal Palace) | Throw In | 3, 6 s | shot, no goal |
| C5 | 3754340 / 70 | Swansea City (at West Bromwich Albion) | Corner | 3, 6 s | out of play |
| C5 | 3754249 / 89 | Manchester City (v Aston Villa) | Corner | 3, 11 s | out of play |

"Closest to the centre" shows typical *inputs*, not good or famous examples. The pre-registered check
that an analyst can tell the clusters apart on the pitch has **not been done** (it needs a person,
ideally blind to the labels; §5 of DAY3_REPORT proposes the protocol).

## 4. Matches and teams

* **Every cluster appears in all 380 matches and for all 20 teams.** Match-level share ranges (10th-90th
  percentile): C1 27-43%, C2 20-31%, C3 13-24%, C4 7-14%, C5 7-14%.
* **No cluster is dominated by one team:** the largest single-team share of any cluster is 6.7% (Leicester
  City in C4) against Leicester's 4.8% of all possessions, a lift of 1.40; all other lifts are 1.16-1.25.
* **Arsenal vs the other 19 teams** (all scoped possessions; 95% intervals from 1,000 bootstrap resamples
  of matches; figure `clusters_arsenal_vs_league.png`):

| | Arsenal (38 matches) | Others (380 matches) | Intervals overlap? |
|---|---|---|---|
| C1 long, multi-player | 42.5% [39.6, 45.4] | 34.6% [33.9, 35.2] | no |
| C2 short forward from own half | 23.8% [22.2, 25.5] | 26.0% [25.5, 26.4] | no |
| C3 short, wide | 17.8% [16.2, 19.4] | 18.7% [18.2, 19.1] | yes |
| C4 direct long balls from restarts | 7.0% [5.6, 8.2] | 10.5% [10.2, 10.9] | no |
| C5 attacking-third restarts | 8.9% [7.9, 9.9] | 10.3% [10.0, 10.6] | no |

  Arsenal had more long multi-player possessions and fewer direct long balls from restarts than the rest
  of the league. This is consistent with their 57.5% pass-share possession estimate (Day 2), and it is
  descriptive: game state, opponents' defensive choices and squad quality are not controlled, and the
  intervals treat matches, not possessions, as independent.
