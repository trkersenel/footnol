# FOOTNOL

**Football tactical intelligence from event data, tracking data and broadcast video.**

FOOTNOL aims to *discover* tactical patterns (how a team builds up, presses, attacks and transitions)
automatically from data, then explain them with evidence: pitch visualisations, the underlying events
and, later, video clips. It is not a statistics dashboard: statistics are the foundation, and pattern
discovery is the goal.

| Audience | What they get |
|---|---|
| Fans | Clear explanations of how a team or player performs |
| Analysts and scouts | Reproducible metrics, tactical patterns and the evidence behind them |

**Planned modules:** Team Intelligence · Tactical Playbook · Player Intelligence · Match Intelligence ·
AI Tactical Assistant (evidence-based answers built on the modules above; no LLM until there is real
analysis for it to explain).

## Current stage: Day 7 (pitch geometry vs tactical behaviour)

**Day 7** ([docs/DAY7_REPORT.md](docs/DAY7_REPORT.md), [methodology](docs/GEOMETRY_METHODOLOGY.md),
[plan](docs/DAY7_PLAN.md)):

* **The bound is exact:** path directness = (end x − start x) / path length, so the space ahead of the
  start limits it. Start coordinates enter as restricted cubic splines learned on training matches only.
* **Result: mostly geometry.** Start coordinates alone (7 spline columns) predict held-out directness
  better than Day 6's full model (R² 0.107 vs 0.092). Day 6's regain-third terms shrink by 83% and add
  nothing out of sample. Regain type adds a little only through goalkeeper possessions; for outfield
  regains it adds nothing on any of seven outcomes. Match context adds nothing beyond geometry.
* **What survives:** small, reproducible team differences (0.07 possession SDs; rankings depend on the
  outcome). **Arsenal** is slightly below average after adjustment (−0.019, rank 15), not after
  correcting for 20 teams. The test matches were re-used (fourth time); nothing is called confirmed.

<p>
<img src="docs/images/geometry_start_vs_directness.png" width="48%" alt="Start location vs path directness">
<img src="docs/images/geometry_model_comparison.png" width="48%" alt="Nested model comparison">
</p>

## Day 6 (possession regain and context)

**Day 6** ([docs/DAY6_REPORT.md](docs/DAY6_REPORT.md), [methodology](docs/REGAIN_METHODOLOGY.md),
[plan](docs/DAY6_PLAN.md)):

* **How each possession began:** a conservative, rule-based label from StatsBomb events (interception,
  tackle/duel won, opponent error, ball recovery, goalkeeper, restart, same team, unknown) read from a
  short evidence window, because the winning event is often filed in the opponent's possession. Three
  rule problems found by reading event sequences by hand were fixed before the results.
* **Where:** regain location, first own event and end of the previous possession kept as separate fields;
  opponent events mirrored; nothing missing is filled with zero.
* **Result:** in 28,631 open-play possessions, regain *location* is associated with path directness far
  more than regain *type* (out-of-sample R² 0.004 → 0.092, mostly from the third). The location is in
  effect the start location and the association is largely pitch geometry. Only goalkeeper possessions
  stand out by type. Day 5's team differences barely move; **Arsenal's regain profile is close to the
  league's**. The test matches were re-used (third time), so nothing is called confirmed.

<p>
<img src="docs/images/regains_directness_by_type.png" width="48%" alt="Path directness by regain type">
<img src="docs/images/regains_type_by_zone.png" width="48%" alt="Regain type x regain third">
</p>

## Day 5 (continuous open-play directness and team differences)

**Day 5** ([docs/DAY5_REPORT.md](docs/DAY5_REPORT.md), [methodology](docs/DIRECTNESS_METHODOLOGY.md)):

* **Directness, defined before team results were seen:** primary = path directness (net forward
  progression / total ball-path length, in [−1, 1]); secondary = vertical speed and forward-pass ratio;
  possession length kept as a separate dimension. Composite indices and PCA compared, not used as primary.
* **Context before each possession:** score from earlier possessions only (official scores reproduced),
  minute from the repaired clock, home/away and opponent from metadata, red cards before the first own event.
* **Model:** team + opponent (sum-to-zero) + context, 1,000-resample match bootstrap, ICC, replication on
  held-out matches, 11 pre-registered sensitivity variants.
* **Result:** team differences are real but small (team SD 0.08 possession SD, ICC 0.15) and replicate on
  test matches (r = 0.57). Context adjustment changes almost nothing. **Arsenal is not distinguishable
  from the average team** (adjusted −0.016 [−0.031, 0.001], 14th of 20).

<p>
<img src="docs/images/directness_team_effects.png" width="48%" alt="Team differences in open-play path directness">
<img src="docs/images/directness_arsenal_by_context.png" width="48%" alt="Arsenal directness by context">
</p>

## Day 4 (open play and a corrected evaluation protocol)

**Day 4** ([docs/DAY4_REPORT.md](docs/DAY4_REPORT.md), [methodology](docs/OPEN_PLAY_METHODOLOGY.md)):

* **Open-play classification** from StatsBomb's own restart types (corner, free kick, throw-in, goal
  kick, kick-off, penalty): 31,804 open-play, 39,427 restart-origin and 272 drop-ball possessions; every
  restart is the first event of its possession; 4 play-pattern conflicts flagged.
* **Corrected protocol:** match-level train / validation / test (228 / 76 / 76, date-stratified,
  team-balanced), selection rules committed before the run, validation-only model selection, and a
  test set locked until the configuration was frozen (hash-checked).
* **Result:** in open play only a two-way split is stable (test: seed ARI ≥ 0.98, bootstrap ≥ 0.93):
  longer, less vertical possessions vs short, vertical ones from deeper. It is a cut through one
  continuous distribution (unimodal, bimodality 0.33 vs 0.34 null), not two types. Day 3's five clusters
  depended on restarts. **No open-play tactical pattern is claimed.** Arsenal: 58.1% vs 54.6% in the
  longer, less vertical half, in every game state.

<p>
<img src="docs/images/open_play_model_selection.png" width="48%" alt="Day 4 model selection on validation matches">
<img src="docs/images/open_play_football_metrics.png" width="48%" alt="Open-play clusters in football terms">
</p>

## Day 3 (first pattern-discovery experiment)

**Day 3** ([docs/DAY3_REPORT.md](docs/DAY3_REPORT.md), [methodology](docs/CLUSTERING_METHODOLOGY.md),
[interpretation](docs/CLUSTER_INTERPRETATION.md)):

* **Leakage-safe clustering pipeline:** 63,199 possessions from all 380 matches, split **by match**
  (266 training / 114 held-out, seed 2016); scaling and K-Means fitted on training matches only
  (scikit-learn `Pipeline`); outcome columns (shots, goals, xG, end location, outcome) refused as inputs.
* **Seven documented style features** (start x, passes, tempo, forward-pass ratio, pass length, central
  share, carry share) chosen from 21 candidates; every exclusion has a reason.
* **Result, stated honestly:** a 5-cluster K-Means partition is reproducible (seed ARI ≥ 0.93, match
  bootstrap ≥ 0.90, season halves 0.96, present in all 380 matches), but structure is weak (silhouette
  0.19 vs 0.12 null), Ward disagrees (ARI 0.38), and **open play alone fails the stability threshold**.
  These are regions of a continuous style space, two of them mostly restart situations, **not
  discovered tactics**. Arsenal: 42.5% long multi-player possessions vs 34.6% for the rest of the league.

<p>
<img src="docs/images/clusters_football_metrics.png" width="48%" alt="Clusters in football terms">
<img src="docs/images/clusters_arsenal_vs_league.png" width="48%" alt="Arsenal cluster shares vs the league">
</p>


**Day 2** (all numbers in [docs/SEASON_ANALYSIS.md](docs/SEASON_ANALYSIS.md) and [docs/DAY2_REPORT.md](docs/DAY2_REPORT.md)):

* **Idempotent season pipeline:** matches discovered from metadata, one match in memory at a time,
  per-match Parquet tables plus a manifest, resumable and validated. **All 380 Premier League 2015/16
  matches** are processed, including Arsenal's 38; goals equal the official score in every match.
* **Team & Player Intelligence v1:** Arsenal W20 D11 L7, 65-36, xG 65.1 vs 33.6 against; per-90
  metrics on an event-derived minutes basis; league percentiles (per-match rates, all 20 teams).
  Passes, completed passes, shots and xG are identical to mplsoccer's independent parser in 76/76 rows.
* **Possession sequences:** 71,503 possessions (StatsBomb ids, documented edge cases, six outcome
  classes, exact reconciliation of shots and xG), the first descriptive tactical analysis
  (eight questions, five figures) and a reproducible **feature table** for pattern discovery
  ([research note](docs/RESEARCH_NOTE_PATTERN_DISCOVERY.md)). No clustering has been run yet.

**Day 1:** StatsBomb loader (62-column schema, validation), match metrics, pass/shot maps, event
heatmap, passing network, Metrica tracking exploration.

254 tests (local run) and a Ruff lint run. CI runs both on Ubuntu and macOS (Apple Silicon); the macOS
job is sometimes cancelled when GitHub cannot assign a runner, so check the Actions tab for the status of
a given commit (Day 5 status: DAY5_REPORT §13; Day 6: DAY6_REPORT §13; Day 7: DAY7_REPORT §13).

**Demo data:** Arsenal, Premier League 2015/16. Arsenal has complete 2003/04 and 2015/16 seasons in
StatsBomb Open Data; 2015/16 is the only one released with the whole league. **There is no free
StatsBomb data for Arsenal from 2025 or later**; see [the dataset report](docs/DATASET_EXPLORATION.md).

<p>
<img src="docs/images/league_percentiles_arsenal_2_27.png" width="48%" alt="Arsenal vs the 2015/16 Premier League">
<img src="docs/images/possession_progression_arsenal.png" width="48%" alt="How far Arsenal possessions progress">
</p>

<p>
<img src="docs/images/shot_map_arsenal_3754171.png" width="48%" alt="Arsenal shot map vs Manchester United">
<img src="docs/images/passing_network_arsenal_3754171.png" width="48%" alt="Arsenal passing network vs Manchester United">
</p>
<p>
<img src="docs/images/event_heatmap_ozil_3754171.png" width="48%" alt="Özil event-location heatmap">
<img src="docs/images/tracking_heatmap_metrica_game1_home_7.png" width="48%" alt="Metrica tracking heatmap">
</p>

*Left to right, top to bottom: Arsenal shot map and passing network (Arsenal 3-0 Manchester United,
2015-10-04); Özil's on-ball event locations; a continuous tracking heatmap from an unrelated, anonymised
Metrica sample game. The two data sources are never combined.*

## Installation

Developed for a MacBook Air M1 (8 GB RAM) with Python **3.11** (any 3.11+ works; pandas 3 needs ≥ 3.11).
No GPU or CUDA is used. All pinned dependencies have prebuilt wheels for Apple Silicon.

```bash
git clone https://github.com/trkersenel/footnol.git
cd footnol
python3.11 -m venv .venv
source .venv/bin/activate
python --version
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pip install -e .
python -m pytest
```

No Python 3.11 yet? On macOS: `brew install python@3.11` (it installs to `/opt/homebrew/bin/python3.11`).

Setup tips (learned on the M1):
* `python --version` must print 3.11.x and the prompt must start with `(.venv)`. Otherwise packages go into
  your global Python and can break other projects (e.g. pandas 3 is incompatible with `fastf1`).
* Use `python -m pip` / `python -m pytest`, so they always run inside the active `.venv`.
* zsh does not treat `# ...` after a command as a comment by default, so don't paste inline comments.
* In every new terminal: `cd footnol && source .venv/bin/activate`.
* Optional: [`uv`](https://docs.astral.sh/uv/) does the same faster (`uv venv --python 3.11 .venv`,
  `uv pip install -r requirements-dev.txt -e .`).

`requirements.txt` holds runtime pins (numpy, pandas, matplotlib, mplsoccer, pyarrow for Parquet);
`requirements-dev.txt` adds pytest, Ruff and Jupyter Notebook. `pip install -e .` makes `import footnol` work from scripts, tests
and notebooks.

## Run the analysis

Day 2 (season level):

```bash
python scripts/process_season.py
python scripts/process_season.py --all-teams
python scripts/validate_season.py
python scripts/season_report.py
python scripts/possession_analysis.py
python scripts/build_features.py
python scripts/transition_shots.py
```

Day 3 (pattern discovery; needs the 380-match league at pipeline v2.6):

```bash
python scripts/run_pattern_discovery.py --k 5 --alt-k 3
```

Day 4 (open play; pipeline v2.7; the test stage runs only after the select stage froze the model):

```bash
python scripts/run_open_play_discovery.py --stage select
python scripts/run_open_play_discovery.py --stage test
```

Day 5 (directness; pipeline v2.8; the test stage runs only after the develop stage froze the plan):

```bash
python scripts/run_directness_analysis.py --stage develop
python scripts/run_directness_analysis.py --stage test
```

Day 6 (regains; pipeline v2.9; uses Day 5's frozen winsor limits; about 9 minutes, 1.2 GB peak):

```bash
python scripts/run_regain_analysis.py
```

Day 7 (geometry; reads the Day 6 table and Day 5's frozen limits, writes only `data/processed/geometry/`;
about 45 s, 1.3 GB peak):

```bash
python scripts/run_geometry_analysis.py
```

About 2 minutes and 1.3 GB peak memory; tables in `data/processed/clustering/`, figures `clusters_*.png`.

1. Arsenal's 38 matches (idempotent; re-runs skip finished matches).
2. All 380 matches for the league baseline (~1.1 GB raw JSON downloaded once, ~2.5 min processing).
3. Independent cross-check against mplsoccer (downloads the events again).
4. Team, player and league report; 5. possession analysis + figures; 6. feature dataset.

Day 1:

```bash
python scripts/statsbomb_coverage.py --verify-files
python scripts/day1_analysis.py
python scripts/metrica_exploration.py
jupyter notebook notebooks/
```

1. Coverage report (downloads ~7 MB of metadata).
2. 3 Arsenal matches -> metrics + 9 figures.
3. Metrica Sample Game 1 (~66 MB) -> tracking report + heatmap.
4. Notebooks: `01` exploration, `02` visualisations.

Outputs go to `data/processed/` (`metrics/`, `reports/`, `visualizations/`), which is git-ignored and
fully reproducible.

```python
from footnol.data.loader import StatsBombLoader
from footnol.analytics import basic_metrics as bm
from footnol.visualization import pitch

loader = StatsBombLoader()
events = loader.events(3754171)                  # Arsenal 3-0 Manchester United
bm.team_match_summary(events)                    # passes, shots, goals, xG, possession estimates
pitch.plot_shot_map(events, "Arsenal").savefig("shots.png")
```

## Repository structure

```
footnol/
├── config/day1_matches.json   # which match IDs are used and why
├── data/                      # raw/ and processed/ are git-ignored (see data/README.md)
├── docs/                      # architecture, data dictionary, dataset + tracking reports, Day 1 report
├── notebooks/                 # exploration only; all logic is imported from src/
├── scripts/                   # reproducible entry points
├── src/footnol/
│   ├── paths.py
│   ├── data/          loader.py (StatsBomb) · metrica.py (tracking) · download.py
│   ├── pipeline/      season.py (idempotent per-match processing)
│   ├── analytics/     basic_metrics.py · possessions.py · season.py · possession_analysis.py · features.py
│   └── visualization/ pitch.py · possessions.py
└── tests/                     # loader, metrics, pitch/coordinates, Metrica parser
```

Additions to the original plan, each with a reason: `pyproject.toml` (editable install for the `src/`
layout), `requirements-dev.txt` (keeps Jupyter out of runtime deps), `config/` (documented match
selection), `scripts/` (reproducible runs outside notebooks), `data/raw/metrica/`, `data/download.py`,
`data/metrica.py`, and `docs/images/` (5 small showcase PNGs so the docs render on GitHub).

## Documentation

| Document | Content |
|---|---|
| [docs/DAY7_REPORT.md](docs/DAY7_REPORT.md) | Day 7 report: geometry-conditioned directness, regain types, teams, Arsenal, alternative outcomes |
| [docs/GEOMETRY_METHODOLOGY.md](docs/GEOMETRY_METHODOLOGY.md) | coordinates, outcome definitions, spline features, models, matched cells, split history |
| [docs/DAY7_PLAN.md](docs/DAY7_PLAN.md) | Day 7 plan written before the analysis |
| [docs/DAY6_REPORT.md](docs/DAY6_REPORT.md) | Day 6 report: regain types and locations, models, Arsenal, sensitivity |
| [docs/REGAIN_METHODOLOGY.md](docs/REGAIN_METHODOLOGY.md) | regain rules, evidence window, locations, manual inspection, statistics, split history |
| [docs/DAY6_PLAN.md](docs/DAY6_PLAN.md) | Day 6 plan written before the analysis |
| [docs/DAY2_REPORT.md](docs/DAY2_REPORT.md) | Day 2 report: coverage, season metrics, possessions, tests, open issues |
| [docs/SEASON_ANALYSIS.md](docs/SEASON_ANALYSIS.md) | season pipeline, Team/Player Intelligence v1, league baseline, possession answers |
| [docs/POSSESSION_METHODOLOGY.md](docs/POSSESSION_METHODOLOGY.md) | possession segmentation, edge cases, features, outcomes, validation |
| [docs/RESEARCH_NOTE_PATTERN_DISCOVERY.md](docs/RESEARCH_NOTE_PATTERN_DISCOVERY.md) | feature design and the next (clustering) experiment |
| [docs/DAY1_REPORT.md](docs/DAY1_REPORT.md) | Day 1 engineering report: results, problems, next steps |
| [docs/DATASET_EXPLORATION.md](docs/DATASET_EXPLORATION.md) | StatsBomb coverage, Arsenal decision, schema, orientation check, limitations |
| [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md) | internal schema, metric definitions, coordinate conventions, missing data |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | design, decisions and trade-offs, future tracking/video integration |
| [docs/TRACKING_EXPLORATION.md](docs/TRACKING_EXPLORATION.md) | Metrica tracking data: structure, verified facts, future uses |
| [data/README.md](data/README.md) | downloading, raw vs processed, licensing |

## Data sources and attribution

<img src="https://raw.githubusercontent.com/hudl/open-data/master/img/SB%20-%20Icon%20Lockup%20-%20Colour%20positive.png" alt="StatsBomb logo" width="220">

* **Event data: [Hudl StatsBomb Open Data](https://github.com/hudl/open-data).** Data provided by
  StatsBomb, used under its open-data terms for research. Raw files are not redistributed here.
* **Tracking data: [Metrica Sports sample data](https://github.com/metrica-sports/sample-data).**
  Anonymised sample games, used for exploration only.
* **Broadcast video (planned): [SoccerNet](https://www.soccer-net.org/).** Videos require an NDA and
  will never be committed or redistributed.

Datasets are only combined when they verifiably describe the same match and their clocks have been
synchronised (see [ARCHITECTURE.md](docs/ARCHITECTURE.md)).
