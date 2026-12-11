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

## Current stage: Day 1 (foundation)

What exists and has been executed and verified:

* A reusable **StatsBomb loader**: lazy download, local cache, 62-column internal schema, raw JSON
  always accessible, validation that reports instead of silently dropping data.
* **Team and player metrics** with documented definitions: passes and completion, shots on target,
  goals (incl. own goals), xG, assists, key passes, two possession estimates, minutes from events.
  Goals reconcile with official scores, and pass/shot/xG totals match `mplsoccer`'s independent parser.
* **Pitch visualisations:** pass map, shot map, event-location heatmap, passing network, with the
  coordinate orientation **verified on the data** before plotting.
* **Tracking exploration** (Metrica, kept separate): format, 25 Hz frames, half-time side switch,
  event-tracking sync check, a continuous tracking heatmap.
* 62 unit tests and two executed notebooks.

**Demo data:** Arsenal, Premier League 2015/16. Arsenal has complete 2003/04 and 2015/16 seasons in
StatsBomb Open Data; 2015/16 is the only one released with the whole league. **There is no free
StatsBomb data for Arsenal from 2025 or later**; see [the dataset report](docs/DATASET_EXPLORATION.md).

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

# Option A: uv (fast; installs Python 3.11 for you if missing)
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements-dev.txt -e .

# Option B: standard venv (needs python3.11, e.g. `brew install python@3.11`)
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e .

pytest            # 62 tests, ~3 s, no network needed
```

`requirements.txt` holds runtime pins (numpy, pandas, matplotlib, mplsoccer); `requirements-dev.txt`
adds pytest and Jupyter Notebook. `pip install -e .` makes `import footnol` work from scripts, tests
and notebooks.

## Run the first analysis

```bash
python scripts/statsbomb_coverage.py --verify-files   # coverage report (~7 MB metadata)
python scripts/day1_analysis.py                       # 3 Arsenal matches -> metrics + 9 figures
python scripts/metrica_exploration.py                 # Metrica Sample Game 1 (~66 MB) -> report + heatmap
jupyter notebook notebooks/                           # 01 exploration, 02 visualisations
```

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
│   ├── analytics/     basic_metrics.py
│   └── visualization/ pitch.py
└── tests/                     # loader, metrics, pitch/coordinates, Metrica parser
```

Additions to the original plan, each with a reason: `pyproject.toml` (editable install for the `src/`
layout), `requirements-dev.txt` (keeps Jupyter out of runtime deps), `config/` (documented match
selection), `scripts/` (reproducible runs outside notebooks), `data/raw/metrica/`, `data/download.py`,
`data/metrica.py`, and `docs/images/` (5 small showcase PNGs so the docs render on GitHub).

## Documentation

| Document | Content |
|---|---|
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
