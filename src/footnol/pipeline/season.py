"""Season pipeline: process every match of a competition-season, one match at a time.

Design guarantees
-----------------
* **Reuses the Day 1 code**: downloads and caching via ``StatsBombLoader``
  (raw JSON is never modified), metrics via ``basic_metrics``, possessions via
  ``possessions``. Nothing here re-implements parsing or metrics.
* **One match in memory at a time** (~3.5k events). Season analytics read the
  small per-match tables, never all events at once (8 GB RAM target).
* **Idempotent and resumable.** Each table is written per match to
  ``<table>/<match_id>.parquet`` through a temporary file + atomic rename. A
  per-match *manifest* is written last and marks the match complete. On a re-run
  a match is skipped when its manifest exists, its outputs exist, the raw file
  sizes are unchanged and ``PIPELINE_VERSION`` matches; otherwise it is rebuilt
  (overwriting, never appending, so nothing can be duplicated). Interrupted
  downloads leave only ``*.part`` files, which the downloader discards and
  restarts (file-level resume; files are ~3 MB).
* **Validation that fails loudly.** A match whose events fail validation or whose
  event-derived goals differ from the official score is marked ``failed`` with
  the reason; it is never silently written.

Output layout (git-ignored)::

    data/processed/statsbomb/competition_<cid>_season_<sid>/
        events/<match_id>.parquet          normalised events (62 columns)
        lineups/<match_id>.parquet
        team_match/<match_id>.parquet      2 rows: team_match_summary
        player_match/<match_id>.parquet    player_match_summary (incl. minutes)
        possessions/<match_id>.parquet     extract_possessions
        manifests/<match_id>.json          provenance + processing summary
        match_summary.csv                  one row per match (rebuilt each run)
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from footnol.analytics import basic_metrics as bm
from footnol.analytics.possessions import extract_possessions, validate_possessions
from footnol.data.loader import StatsBombLoader, validate_events
from footnol.paths import PROCESSED_DIR

logger = logging.getLogger(__name__)

# Bump when processing logic changes: every match is then rebuilt on the next run.
PIPELINE_VERSION = "2.6"  # 2.6: ordered-path features (forward/lateral distance, final-third entries, central share, pass length)
TABLES = ("events", "lineups", "team_match", "player_match", "possessions")
SUMMARY_COLUMNS = [
    "match_id", "match_date", "home_team", "away_team", "home_score", "away_score",
    "n_events", "n_passes", "n_completed_passes", "n_shots", "total_xg",
    "n_possessions", "clock_anomalies", "validation_warnings", "status", "error",
]


@dataclass(frozen=True)
class SeasonStore:
    """Paths of one competition-season's processed data."""

    competition_id: int
    season_id: int
    base_dir: Path = PROCESSED_DIR / "statsbomb"

    @property
    def root(self) -> Path:
        return self.base_dir / f"competition_{self.competition_id}_season_{self.season_id}"

    def table_path(self, table: str, match_id: int) -> Path:
        return self.root / table / f"{match_id}.parquet"

    def manifest_path(self, match_id: int) -> Path:
        return self.root / "manifests" / f"{match_id}.json"

    @property
    def summary_path(self) -> Path:
        return self.root / "match_summary.csv"

    def read_table(self, table: str, match_ids: Iterable[int] | None = None) -> pd.DataFrame:
        """Concatenate a per-match table. Use only for small tables (not ``events``) at season scale."""
        folder = self.root / table
        files = sorted(folder.glob("*.parquet")) if match_ids is None else \
            [self.table_path(table, m) for m in match_ids]
        frames = [pd.read_parquet(f) for f in files if f.exists()]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _atomic_write_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _source_sizes(loader: StatsBombLoader, match_id: int) -> dict[str, int]:
    return {kind: loader.path_for(f"{kind}/{match_id}.json").stat().st_size for kind in ("events", "lineups")}


def _is_up_to_date(loader: StatsBombLoader, store: SeasonStore, match_id: int) -> dict | None:
    path = store.manifest_path(match_id)
    if not path.exists():
        return None
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("pipeline_version") != PIPELINE_VERSION:
        return None
    if not all(store.table_path(t, match_id).exists() for t in TABLES):
        return None
    if not all(loader.is_cached(f"{k}/{match_id}.json") for k in ("events", "lineups")):
        return None
    if manifest.get("source_sizes") != _source_sizes(loader, match_id):
        return None
    return manifest


def process_match(loader: StatsBombLoader, store: SeasonStore, match: dict, force: bool = False) -> dict:
    """Process one match end to end and return its summary row (see ``SUMMARY_COLUMNS``)."""
    mid = int(match["match_id"])
    base = {
        "match_id": mid,
        "match_date": str(pd.Timestamp(match["match_date"]).date()),
        "home_team": match["home_team"], "away_team": match["away_team"],
        "home_score": int(match["home_score"]), "away_score": int(match["away_score"]),
    }
    if not force and (manifest := _is_up_to_date(loader, store, mid)):
        return {**manifest["summary"], "status": "skipped_up_to_date", "error": None}

    events = loader.events(mid)
    lineups = loader.lineups(mid)
    report = validate_events(events, lineups, log=False)
    if not report.ok:
        raise ValueError(f"validation errors: {report.errors}")
    team = bm.team_match_summary(events)
    bm.reconcile_goals(team, {**match, "match_id": mid})  # raises on mismatch
    players = bm.player_match_summary(events)
    possessions = extract_possessions(events)
    poss_check = validate_possessions(events, possessions)
    if poss_check["errors"]:
        raise ValueError(f"possession validation errors: {poss_check['errors']}")

    passes = bm.pass_events(events)
    summary = {
        **base,
        "n_events": len(events),
        "n_passes": len(passes),
        "n_completed_passes": int(bm.is_completed_pass(passes).sum()),
        "n_shots": len(bm.shot_events(events)),
        "total_xg": round(float(bm.shot_events(events)["shot_xg"].sum()), 3),
        "n_possessions": len(possessions),
        "clock_anomalies": bm.count_clock_anomalies(events),
        "validation_warnings": len(report.warnings),
    }
    for name, df in (("events", events), ("lineups", lineups), ("team_match", team.reset_index()),
                     ("player_match", players), ("possessions", possessions)):
        _atomic_write_parquet(df, store.table_path(name, mid))
    manifest = {
        "match_id": mid,
        "pipeline_version": PIPELINE_VERSION,
        "processed_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "source_sizes": _source_sizes(loader, mid),
        "validation_warnings": report.warnings,
        "possession_validation": poss_check,
        "summary": summary,
    }
    _atomic_write_text(json.dumps(manifest, indent=1, default=str), store.manifest_path(mid))
    return {**summary, "status": "processed", "error": None}


def run_season(competition_id: int, season_id: int, team: str | None = None, force: bool = False,
               loader: StatsBombLoader | None = None, store: SeasonStore | None = None,
               limit: int | None = None) -> pd.DataFrame:
    """Process all matches of a competition-season (optionally only ``team``'s matches).

    Matches are discovered from StatsBomb metadata, never from a hard-coded list.
    Returns the summary of the selected matches and rewrites ``match_summary.csv``
    from all completed manifests plus this run's failures.
    """
    loader = loader or StatsBombLoader()
    store = store or SeasonStore(competition_id, season_id)
    matches = loader.matches(competition_id, season_id)
    if team is not None:
        matches = matches[(matches["home_team"] == team) | (matches["away_team"] == team)]
        if matches.empty:
            raise ValueError(f"no matches for {team!r} in competition {competition_id}, season {season_id}")
    if limit is not None:
        matches = matches.head(limit)

    rows = []
    for i, match in enumerate(matches.to_dict("records"), start=1):
        mid = int(match["match_id"])
        try:
            row = process_match(loader, store, match, force=force)
        except Exception as exc:  # one bad match must not stop the season
            logger.error("match %s failed: %s", mid, exc)
            row = {"match_id": mid, "match_date": str(pd.Timestamp(match["match_date"]).date()),
                   "home_team": match["home_team"], "away_team": match["away_team"],
                   "home_score": match["home_score"], "away_score": match["away_score"],
                   "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        rows.append(row)
        logger.info("[%d/%d] %s %s", i, len(matches), mid, row["status"])

    run_summary = pd.DataFrame(rows).reindex(columns=SUMMARY_COLUMNS)
    _write_store_summary(store, run_summary)
    return run_summary


def _write_store_summary(store: SeasonStore, run_summary: pd.DataFrame) -> None:
    manifests = sorted((store.root / "manifests").glob("*.json"))
    done = pd.DataFrame([json.loads(p.read_text(encoding="utf-8"))["summary"] for p in manifests])
    if not done.empty:
        done["status"], done["error"] = "processed", None
    failed = run_summary[run_summary["status"] == "failed"]
    if not done.empty and not failed.empty:
        done = done[~done["match_id"].isin(failed["match_id"])]
    frames = [f for f in (done, failed) if not f.empty]
    summary = pd.concat(frames, ignore_index=True).reindex(columns=SUMMARY_COLUMNS) if frames \
        else pd.DataFrame(columns=SUMMARY_COLUMNS)
    summary = summary.sort_values(["match_date", "match_id"]).drop_duplicates("match_id", keep="last")
    store.root.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(summary.to_csv(index=False), store.summary_path)


def check_coverage(run_summary: pd.DataFrame, expected_match_ids: Iterable[int]) -> dict:
    """Compare processed matches with the metadata. Any gap is reported, never hidden."""
    expected = set(int(m) for m in expected_match_ids)
    ok = set(run_summary.loc[run_summary["status"].isin(["processed", "skipped_up_to_date"]), "match_id"].astype(int))
    return {
        "expected": len(expected),
        "ok": len(ok & expected),
        "missing": sorted(expected - ok),
        "unexpected": sorted(ok - expected),
        "failed": run_summary.loc[run_summary["status"] == "failed", ["match_id", "error"]].to_dict("records"),
        "complete": expected == ok,
    }
