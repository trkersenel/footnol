# FOOTNOL architecture

**Stage:** Day 1 foundation. This document describes what exists, why it is built this way, and how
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
| Presentation | `visualization/pitch.py` | coordinate transforms, orientation checks, figures | compute metrics beyond what a plot needs |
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

## 3. Data-flow rules

1. **One source per analysis unit.** A DataFrame row always comes from exactly one provider and one
   match. Cross-source joins require the match identity check in section 4.
2. **Raw is immutable.** Nothing writes into `data/raw` except the downloader.
3. **Generated is reproducible.** Everything in `data/processed` can be deleted and rebuilt by the scripts.
4. **Selection is documented.** Match IDs live in `config/` with a reason, never as magic numbers.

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
