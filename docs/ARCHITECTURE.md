# FOOTNOL architecture

**Stage:** Day 2 (season pipeline, possession sequences, feature table). Day 1 foundation below is unchanged. This document describes what exists, why it is built this way, and how
tracking and video data will plug in later without breaking the "never mix unrelated datasets" rule.

## 1. Current architecture

```mermaid
flowchart LR
    subgraph Sources["External sources (read-only)"]
        SB[(StatsBomb Open Data<br/>hudl/open-data)]
        MS[(Metrica sample-data)]
    end
    subgraph Raw["data/raw (git-ignored cache)"]
        SBR[statsbomb/<br/>repo-shaped JSON]
        MSR[metrica/<br/>CSV]
    end
    subgraph Pkg["src/footnol"]
        DL[data.download<br/>atomic HTTP fetch]
        LD[data.loader<br/>normalise + validate]
        MT[data.metrica<br/>parse tracking]
        AN[analytics.basic_metrics<br/>team / player metrics]
        VZ[visualization.pitch<br/>coordinates + plots]
    end
    subgraph Out["data/processed (git-ignored)"]
        M[metrics/*.csv]
        R[reports/*.md]
        V[visualizations/*.png]
    end
    SB --> DL --> SBR --> LD --> AN --> M
    LD --> VZ --> V
    AN --> R
    MS --> DL --> MSR --> MT --> VZ
```

Entry points: `scripts/statsbomb_coverage.py`, `scripts/day1_analysis.py`,
`scripts/metrica_exploration.py`, and the notebooks (exploration only; they import from `src/`).

| Layer | Module | Responsibility | Does **not** |
|---|---|---|---|
| I/O | `data/download.py` | download to `.part`, validate, rename atomically | parse anything |
| Ingestion | `data/loader.py` | cache, raw JSON access, normalisation to the internal schema, validation | compute football metrics |
| Ingestion | `data/metrica.py` | parse tracking/event CSVs, direction normalisation | join with StatsBomb |
| Analytics | `analytics/basic_metrics.py` | pure functions DataFrame -> DataFrame, documented definitions | plot or read files |
| Analytics | `analytics/possessions.py` | possession chains (StatsBomb ids), features, outcomes, validation | re-segment possessions on its own |
| Analytics | `analytics/season.py` | season results, league table, percentiles, player per-90 from per-match tables | read raw events |
| Analytics | `analytics/possession_analysis.py` | descriptive answers (definition, n, result, limitations) | claim causes |
| Analytics | `analytics/features.py` | possession feature table, leakage guard, scaling, redundancy | run machine learning |
| Analytics | `analytics/clustering.py` | Day 3: scope, style features, match split, sklearn Pipeline (log1p -> scaler -> K-Means), evaluation, Ward/DBSCAN probes, leakage probe | read files or plot |
| Analytics | `analytics/open_play.py` | Day 4: restart actions from StatsBomb pass/shot types, possession origin, mutually exclusive analysis groups, counts | cluster or split |
| Analytics | `analytics/protocol.py` | Day 4: match-level train/validation/test split, validation-only candidate evaluation, pre-registered selection rule, freeze / test lock | read files or plot |
| Analytics | `analytics/directness.py` | Day 5: directness components and outcomes, winsorisation, composite index, PCA (fitted on training) | fit team models |
| Analytics | `analytics/context.py` | Day 5: context before each possession (score, minute, home/away, opponent, dismissals), checked against official scores | read files |
| Analytics | `analytics/team_effects.py` | Day 5: OLS with sum-to-zero team/opponent effects, match bootstrap, ICC, replication, analysis plan | read files or plot |
| Analytics | `analytics/regains.py` | Day 6: rule-based regain label per possession from an evidence window (previous + current possession), evidence event, regain / first-event / previous-end locations | read files or fit models |
| Analytics | `analytics/regain_context.py` | Day 6: thirds, 3 x 3 zones, quarters, halves, distance to goal; 1:1 join of labels to possessions (raises on duplicates) | classify |
| Analytics | `analytics/regain_analysis.py` | Day 6: group summaries with match-bootstrap intervals, baseline vs extended model comparison on held-out matches, term effects, interaction support check, leave-one-team-out, single-team model | read files or plot |
| Analytics | `analytics/geometry.py` | Day 7: frame normalisation, pitch checks, directional outcomes, restricted cubic splines and location bins fitted on training rows, frozen-artifact hashing | fit models |
| Analytics | `analytics/geometry_analysis.py` | Day 7: model designs (team/opponent/context/categories/geometry), train-fit / held-score comparison with match-resampled gains, fast match bootstrap, team tables with rank intervals, matched-cell comparison | read files or plot |
| Analytics | `analytics/cluster_interpretation.py` | cluster profiles, representatives, match/team dispersion, team vs league with match-bootstrap intervals | fit models |
| Orchestration | `pipeline/season.py` | one match at a time -> per-match Parquet + manifest; idempotent, resumable | implement metrics (it calls analytics) |
| Presentation | `visualization/pitch.py` | coordinate transforms, orientation checks, figures | compute metrics beyond what a plot needs |
| Presentation | `visualization/possessions.py` | possession figures (start zones, distributions, progression, sequences) | compute metrics |
| Presentation | `visualization/directness.py` | team forest plot, sensitivity, context breakdown, match distribution | compute metrics |
| Presentation | `visualization/regains.py` | regain heatmaps, directness by type, zone grids, team vs league profile, match variation, model comparison | compute metrics |
| Presentation | `visualization/geometry.py` | start vs directness, directness map, raw vs adjusted type differences, model comparison, team effects, Arsenal vs league, matched cells, outcome distributions (reads saved outputs) | compute metrics |
| Presentation | `visualization/clusters.py` | k selection, correlation, input profiles, football metrics, location density, representative paths, team vs league | compute metrics |
| Config | `paths.py`, `config/day1_matches.json` | where data lives; which matches and why | contain logic |

## 2. Key decisions and trade-offs

| Decision | Chosen | Alternatives | Why / trade-off |
|---|---|---|---|
| StatsBomb access | Own loader on stdlib `urllib` + `json` | `statsbombpy` (official client), `mplsoccer.Sbopen`, `kloppy` | Full control over the schema and missing-data semantics, no extra dependencies, and a learning goal. We **use `Sbopen` as an independent cross-check** in verification. Trade-off: we maintain parsing code ourselves. |
| Cache layout | Mirror the repo (`events/<id>.json`) | single Parquet/DB | Trivial to reason about, re-downloadable, never committed. Parquet/DuckDB is planned once many matches are processed (section 4). |
| Raw vs normalised | Both always available (`events_raw`, `include_raw=True`) | normalised only | Normalisation inevitably drops rare attributes; the raw JSON keeps every field reachable. |
| DataFrame library | pandas 3 | polars | Ecosystem fit (mplsoccer, notebooks) and familiarity; event volumes (~3.5k rows per match) are small. Revisit for tracking at scale (145k frames x 60 columns per match). |
| Package layout | `src/` layout + `pyproject.toml` (editable install) | flat modules, `sys.path` hacks | Tests and notebooks import the *installed* package, so import errors surface early. This is the one structural addition to the brief. |
| Dependencies | pinned `requirements.txt` + `requirements-dev.txt` | conda env, uv lock, poetry | Lightest option for an 8 GB M1; verified to resolve to wheels on `aarch64-apple-darwin` + Python 3.11. A full lock file can come later. |
| Minutes played | derived from events | lineup position spells | Lineup spells were shown to be wrong after red cards (`DATASET_EXPLORATION.md`, section 9). |
| Possession | two documented estimates | single "official-looking" number | Avoids presenting an approximation as an official statistic; the gap between methods is informative. |
| Plots | functions returning `Figure`, no `plt.show()` | plotting inside notebooks | Reusable from scripts, notebooks and a future API; testable headless. |
| Colour | validated colour-blind-safe palette + secondary encodings | default matplotlib colours | Readability for every viewer; colour never carries meaning alone. |

### Day 2 data flow

```mermaid
flowchart LR
    META[matches/2/27.json] --> SEL[select matches<br/>team or league]
    SEL -->|one match at a time| LD[loader: events + lineups]
    LD --> VAL{validate events<br/>goals = official score?}
    VAL -->|no| FAIL[status failed<br/>no manifest]
    VAL -->|yes| MET[team_match / player_match]
    LD --> POS[extract_possessions] --> PV{validate_possessions}
    PV -->|errors| FAIL
    MET --> PQ[(per-match Parquet<br/>+ manifest last)]
    PV -->|ok| PQ
    PQ --> SEA[season.py: results, league table,<br/>percentiles, player per-90]
    PQ --> PA[possession_analysis.py + figures]
    PQ --> FT[features.py -> feature dataset]
```

### Day 3 data flow

```mermaid
flowchart LR
    PQ[(possession Parquet<br/>380 matches, v2.6)] --> SC[scope >= 3 events, >= 1 pass<br/>+ style features]
    SC --> SP{split by match<br/>seed 2016}
    SP -->|266 matches| TR[fit: log1p -> scaler -> K-Means]
    SP -->|114 matches| TE[transform + predict only]
    TR --> EV[k scan, seeds, null, bootstrap,<br/>season halves, Ward, DBSCAN]
    TE --> EV
    TE --> IN[profiles, representatives,<br/>team vs league]
    IN --> FIG[clusters_*.png]
```

### Day 4 data flow

```mermaid
flowchart LR
    PQ[(possession Parquet v2.7<br/>origin columns)] --> OP[open_play.add_context<br/>analysis groups]
    OP --> SC[open play, in scope]
    SC --> SP{three-way split<br/>228 / 76 / 76 matches}
    SP -->|train| FIT[fit log1p, scaler, model]
    SP -->|validation| SEL[candidates B-D, gates,<br/>select + freeze]
    FIT --> SEL
    SEL --> FR[(frozen_model.json<br/>SHA-256)]
    FR --> TEST[test stage: once]
    SP -->|test, locked| TEST
    TEST --> ARS[Arsenal case study]
```

### Day 6 data flow

```mermaid
flowchart LR
    EV[(events Parquet v2.9<br/>detail_type, recovery flags)] --> RG[regains.classify_match<br/>one match at a time]
    PQ[(possessions)] --> RG
    RG --> CACHE[(regains.parquet<br/>keyed by regains.py hash)]
    CACHE --> RC[regain_context<br/>zones, 1:1 join]
    PQ --> CX[context + open_play + directness<br/>Day 5 frozen winsor limits]
    CX --> RC
    RC --> SP{Day 4 split}
    SP -->|train -> validation| CMP[baseline vs extended<br/>choose form]
    CMP --> TEST[re-used test matches: once]
    RC --> DESC[full-season description, Arsenal]
```

### Day 7 data flow

```mermaid
flowchart LR
    D6[(Day 6 possession table<br/>cache key checked)] --> OUT7[geometry outcomes]
    OUT7 --> SP{Day 4 split}
    SP -->|train| FIT[knots, levels, OLS]
    SP -->|validation| SEL[interaction rule,<br/>model comparison]
    FIT --> SEL
    SEL --> TEST[re-used test matches: scored once]
    OUT7 --> SEASON[season description:<br/>teams, Arsenal, matched cells]
    H[(hash Day 5/6 outputs<br/>before and after)] -.-> OUT7
```

**Storage decision (Day 2).** Per-match Parquet files, no database (brief), chosen over CSV after a
round-trip test (`docs/SEASON_ANALYSIS.md` §2). Per-match files make reruns idempotent (overwrite, never
append) and let season code read only the small tables it needs. A query engine (DuckDB over the Parquet
files) is the natural next step if cross-season queries become frequent.

## 3. Data-flow rules

1. **One source per analysis unit.** A DataFrame row always comes from exactly one provider and one
   match. Cross-source joins require the match identity check in section 4.
2. **Raw is immutable.** Nothing writes into `data/raw` except the downloader.
3. **Generated is reproducible.** Everything in `data/processed` can be deleted and rebuilt by the scripts.
4. **Selection is documented.** Match IDs live in `config/` with a reason, never as magic numbers;
   season processing discovers matches from metadata.
5. **Validation gates storage.** A match is only marked complete (manifest written) after event and
   possession validation pass and event goals equal the official score.
6. **Labels never leak into clustering features** (`features.clustering_matrix` enforces it).

## 4. Future integration: tracking and video

```mermaid
flowchart TB
    E[Event data<br/>StatsBomb] --> ID{Same real match?<br/>teams, date, score,<br/>kick-off verified}
    T[Tracking data<br/>e.g. Metrica / SkillCorner] --> ID
    V[Broadcast video<br/>SoccerNet] --> ID
    ID -- no --> SEP[Keep separate:<br/>analyse each source alone]
    ID -- yes --> SYNC[Time synchronisation<br/>period + clock offset,<br/>validated on shots/kick-offs]
    SYNC --> FUSE[Fused match model:<br/>events + positions + clips]
    FUSE --> TP[Tactical Playbook<br/>pressing, build-up, transitions]
    FUSE --> AI[AI assistant:<br/>evidence = events + frames + clips]
```

**Identity before fusion.** On Day 1 no two sources are known to share a match: Metrica's samples
are anonymised. SoccerNet (500 broadcast games from six major European leagues, 2014-2017 seasons;
videos require signing an NDA) **may overlap** with StatsBomb's Premier League 2015/16 season. That is
the most promising route to a verified event-to-video link for Arsenal, but it is *unverified*: it
needs a game-by-game check of SoccerNet's game list against `matches/2/27.json`. A shared match
must be established from metadata (competition, date, teams, final score, goal minutes), never assumed.

**Synchronisation, once identity holds:**

* Event clocks are per period (`timestamp`), tracking runs at a fixed frame rate (25 Hz), and video
  has its own timeline with pre-match footage and half-time.
* Estimate an offset per period by aligning anchor events (kick-offs, shots, goals) and **validate it**,
  e.g. the distance between event locations and the tracked ball at the aligned frame. Metrica's own
  events/tracking reach a median of 0.39 m, a useful benchmark.
* Store the mapping (`match_id, period, offset_s, drift, validation_error_m`) as data, not code.

**Planned modules** (not built on Day 1):

| Module | Purpose |
|---|---|
| `footnol/tracking/` | velocities, team shape (width, length, compactness), pitch control |
| `footnol/sync/` | match identity checks + time alignment with validation metrics |
| `footnol/video/` | SoccerNet clip indexing by game time; never redistributes footage |
| `footnol/patterns/` | unsupervised discovery of possession sequences (e.g. clustering pass chains, sequence embeddings) |
| storage | Parquet per match + DuckDB for cross-match queries |
| `api/` + UI | serve metrics and figures to the five product modules |

**Recent seasons (2025+)** would come from another provider and live in their own namespace (e.g.
`data/raw/<provider>/`), with provider-specific definitions. They are compared with StatsBomb-based
numbers only at the level of clearly labelled, definition-aligned metrics, never merged row by row.
