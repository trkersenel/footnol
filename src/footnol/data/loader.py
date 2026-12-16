"""StatsBomb Open Data loader.

Design
------
* **Lazy download + local cache.** Files are fetched on first use from the
  official repository (``hudl/open-data``) and cached under
  ``data/raw/statsbomb/`` using the *same* relative layout as the repo
  (``competitions.json``, ``matches/<competition_id>/<season_id>.json``,
  ``events/<match_id>.json``, ``lineups/<match_id>.json``). Nothing is
  downloaded that was not asked for.
* **Raw JSON is never thrown away.** ``*_raw`` methods return the parsed JSON
  untouched; the normalised DataFrames are a convenience layer on top.
  ``events(..., include_raw=True)`` also attaches each original event dict.
* **Missing fields are explicit.** StatsBomb omits keys rather than writing
  ``null`` (e.g. a completed pass has *no* ``pass.outcome``). Normalisation
  turns absent values into ``NaN``/``None`` and documents what that means
  (see ``docs/DATA_DICTIONARY.md``); boolean flags that StatsBomb only adds
  when true (``under_pressure``, ``pass.cross`` ...) become ``False``.
* **Only the standard library for I/O** (``urllib`` + ``json``), so no extra
  dependency such as ``requests`` or ``statsbombpy`` is required.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from footnol.data.download import DownloadError, RemoteFileNotFound, download_file
from footnol.paths import STATSBOMB_RAW_DIR

logger = logging.getLogger(__name__)

STATSBOMB_BASE_URL = "https://raw.githubusercontent.com/hudl/open-data/master/data"

# StatsBomb pitch: x in [0, 120] (towards the opponent goal), y in [0, 80]
# with the origin in the top-left corner (see docs/DATA_DICTIONARY.md).
PITCH_LENGTH = 120.0
PITCH_WIDTH = 80.0

# Event types whose type-specific JSON key does not follow the
# "lower-case, underscores" rule.
_DETAIL_KEY_OVERRIDES = {"Goal Keeper": "goalkeeper"}

EVENT_COLUMNS: list[str] = [
    # identity & time
    "match_id", "event_id", "index", "period", "timestamp", "time_seconds",
    "minute", "second", "event_type", "event_type_id",
    # context
    "possession", "possession_team", "possession_team_id", "play_pattern",
    "team", "team_id", "player", "player_id", "position",
    # where / how long
    "location_x", "location_y", "duration",
    # flags (absent in JSON == False)
    "under_pressure", "off_camera", "out", "counterpress",
    # generic outcome of the event's type-specific object (NaN == no outcome recorded)
    "outcome",
    "detail_type",                       # type of the event's own detail object (duel.type, goalkeeper.type ...)
    "ball_recovery_offensive",
    "ball_recovery_failure",
    # passes
    "pass_end_x", "pass_end_y", "pass_length", "pass_angle", "pass_height",
    "pass_type", "pass_body_part", "pass_outcome", "pass_recipient",
    "pass_recipient_id", "pass_cross", "pass_switch", "pass_through_ball",
    "pass_shot_assist", "pass_goal_assist", "pass_assisted_shot_id",
    # shots
    "shot_end_x", "shot_end_y", "shot_end_z", "shot_xg", "shot_outcome",
    "shot_type", "shot_body_part", "shot_technique", "shot_first_time",
    "shot_key_pass_id",
    # carries
    "carry_end_x", "carry_end_y",
    # discipline & personnel
    "card", "substitution_replacement", "substitution_replacement_id",
    "player_off_permanent", "tactics_formation", "tactics_lineup",
    "related_events",
]

FLAG_COLUMNS = [
    "under_pressure", "off_camera", "out", "counterpress", "pass_cross",
    "pass_switch", "pass_through_ball", "pass_shot_assist", "pass_goal_assist",
    "shot_first_time", "player_off_permanent",
]

REQUIRED_EVENT_KEYS = ("id", "index", "period", "timestamp", "type", "team")


class DataLoadError(RuntimeError):
    """A file could not be downloaded, read or parsed."""


class DataNotAvailableError(DataLoadError):
    """The requested file is not cached and could not (or may not) be downloaded."""


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def read_json(path: str | Path) -> Any:
    """Read a JSON file, raising :class:`DataLoadError` with context on failure."""
    path = Path(path)
    try:
        with path.open(encoding="utf-8") as fh:
            return json.load(fh)
    except FileNotFoundError as exc:
        raise DataNotAvailableError(f"File not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise DataLoadError(f"Invalid JSON in {path}: {exc}") from exc


def get_nested(obj: Any, *keys: str | int, default: Any = None) -> Any:
    """Safely walk nested dicts/lists: ``get_nested(e, "pass", "outcome", "name")``.

    Returns ``default`` as soon as a key is missing or a value is ``None``.
    """
    for key in keys:
        if isinstance(obj, dict) and key in obj:
            obj = obj[key]
        elif isinstance(obj, list) and isinstance(key, int) and -len(obj) <= key < len(obj):
            obj = obj[key]
        else:
            return default
        if obj is None:
            return default
    return obj


def timestamp_to_seconds(timestamp: str | None) -> float:
    """Convert StatsBomb ``"HH:MM:SS.fff"`` (time *within the period*) to seconds."""
    if not timestamp:
        return float("nan")
    try:
        hours, minutes, seconds = timestamp.split(":")
        return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    except ValueError:
        logger.warning("Unparseable timestamp %r", timestamp)
        return float("nan")


def detail_key(event_type: str) -> str:
    """JSON key of the type-specific object, e.g. ``"Ball Receipt*" -> "ball_receipt"``."""
    if event_type in _DETAIL_KEY_OVERRIDES:
        return _DETAIL_KEY_OVERRIDES[event_type]
    return event_type.lower().replace("*", "").replace("/", "_").strip().replace(" ", "_")


def _xy(location: Any) -> tuple[float, float]:
    if isinstance(location, list) and len(location) >= 2:
        return float(location[0]), float(location[1])
    return float("nan"), float("nan")


def _xyz(location: Any) -> tuple[float, float, float]:
    x, y = _xy(location)
    z = float(location[2]) if isinstance(location, list) and len(location) >= 3 else float("nan")
    return x, y, z


# --------------------------------------------------------------------------- #
# Normalisation (pure functions: raw JSON -> DataFrame)
# --------------------------------------------------------------------------- #
def normalize_competitions(raw: list[dict]) -> pd.DataFrame:
    """One row per competition-season, as listed in ``competitions.json``."""
    df = pd.DataFrame(raw)
    cols = [
        "competition_id", "season_id", "competition_name", "season_name",
        "country_name", "competition_gender", "competition_youth",
        "competition_international", "match_available", "match_available_360",
    ]
    for col in cols:
        if col not in df:
            df[col] = None
    df["has_360"] = df["match_available_360"].notna()
    return df[cols + ["has_360"]].sort_values(["competition_name", "season_name"]).reset_index(drop=True)


def normalize_matches(raw: list[dict]) -> pd.DataFrame:
    """One row per match from ``matches/<competition_id>/<season_id>.json``."""
    rows = []
    for m in raw:
        rows.append(
            {
                "match_id": m.get("match_id"),
                "match_date": m.get("match_date"),
                "kick_off": m.get("kick_off"),
                "competition_id": get_nested(m, "competition", "competition_id"),
                "competition": get_nested(m, "competition", "competition_name"),
                "season_id": get_nested(m, "season", "season_id"),
                "season": get_nested(m, "season", "season_name"),
                "match_week": m.get("match_week"),
                "competition_stage": get_nested(m, "competition_stage", "name"),
                "home_team_id": get_nested(m, "home_team", "home_team_id"),
                "home_team": get_nested(m, "home_team", "home_team_name"),
                "away_team_id": get_nested(m, "away_team", "away_team_id"),
                "away_team": get_nested(m, "away_team", "away_team_name"),
                "home_score": m.get("home_score"),
                "away_score": m.get("away_score"),
                "home_manager": get_nested(m, "home_team", "managers", 0, "name"),
                "away_manager": get_nested(m, "away_team", "managers", 0, "name"),
                "stadium": get_nested(m, "stadium", "name"),
                "referee": get_nested(m, "referee", "name"),
                "match_status": m.get("match_status"),
                "match_status_360": m.get("match_status_360"),
                "data_version": get_nested(m, "metadata", "data_version"),
                "shot_fidelity_version": get_nested(m, "metadata", "shot_fidelity_version"),
                "xy_fidelity_version": get_nested(m, "metadata", "xy_fidelity_version"),
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df["match_date"] = pd.to_datetime(df["match_date"], errors="coerce")
        df = df.sort_values(["match_date", "match_id"]).reset_index(drop=True)
    return df


def _normalize_event(e: dict, match_id: int | None) -> dict[str, Any]:
    event_type = get_nested(e, "type", "name")
    key = detail_key(event_type) if event_type else ""
    detail = e.get(key) if isinstance(e.get(key), dict) else {}
    x, y = _xy(e.get("location"))
    pass_end_x, pass_end_y = _xy(get_nested(e, "pass", "end_location"))
    shot_end_x, shot_end_y, shot_end_z = _xyz(get_nested(e, "shot", "end_location"))
    carry_end_x, carry_end_y = _xy(get_nested(e, "carry", "end_location"))
    lineup = get_nested(e, "tactics", "lineup")
    return {
        "match_id": match_id,
        "event_id": e.get("id"),
        "index": e.get("index"),
        "period": e.get("period"),
        "timestamp": e.get("timestamp"),
        "time_seconds": timestamp_to_seconds(e.get("timestamp")),
        "minute": e.get("minute"),
        "second": e.get("second"),
        "event_type": event_type,
        "event_type_id": get_nested(e, "type", "id"),
        "possession": e.get("possession"),
        "possession_team": get_nested(e, "possession_team", "name"),
        "possession_team_id": get_nested(e, "possession_team", "id"),
        "play_pattern": get_nested(e, "play_pattern", "name"),
        "team": get_nested(e, "team", "name"),
        "team_id": get_nested(e, "team", "id"),
        "player": get_nested(e, "player", "name"),
        "player_id": get_nested(e, "player", "id"),
        "position": get_nested(e, "position", "name"),
        "location_x": x,
        "location_y": y,
        "duration": e.get("duration"),
        "under_pressure": e.get("under_pressure"),
        "off_camera": e.get("off_camera"),
        "out": e.get("out"),
        "counterpress": e.get("counterpress"),
        "outcome": get_nested(detail, "outcome", "name"),
        "detail_type": get_nested(detail, "type", "name"),
        "ball_recovery_offensive": bool(get_nested(e, "ball_recovery", "offensive", default=False)),
        "ball_recovery_failure": bool(get_nested(e, "ball_recovery", "recovery_failure", default=False)),
        "pass_end_x": pass_end_x,
        "pass_end_y": pass_end_y,
        "pass_length": get_nested(e, "pass", "length"),
        "pass_angle": get_nested(e, "pass", "angle"),
        "pass_height": get_nested(e, "pass", "height", "name"),
        "pass_type": get_nested(e, "pass", "type", "name"),
        "pass_body_part": get_nested(e, "pass", "body_part", "name"),
        "pass_outcome": get_nested(e, "pass", "outcome", "name"),
        "pass_recipient": get_nested(e, "pass", "recipient", "name"),
        "pass_recipient_id": get_nested(e, "pass", "recipient", "id"),
        "pass_cross": get_nested(e, "pass", "cross"),
        "pass_switch": get_nested(e, "pass", "switch"),
        "pass_through_ball": get_nested(e, "pass", "technique", "name") == "Through Ball"
        or get_nested(e, "pass", "through_ball"),
        "pass_shot_assist": get_nested(e, "pass", "shot_assist"),
        "pass_goal_assist": get_nested(e, "pass", "goal_assist"),
        "pass_assisted_shot_id": get_nested(e, "pass", "assisted_shot_id"),
        "shot_end_x": shot_end_x,
        "shot_end_y": shot_end_y,
        "shot_end_z": shot_end_z,
        "shot_xg": get_nested(e, "shot", "statsbomb_xg"),
        "shot_outcome": get_nested(e, "shot", "outcome", "name"),
        "shot_type": get_nested(e, "shot", "type", "name"),
        "shot_body_part": get_nested(e, "shot", "body_part", "name"),
        "shot_technique": get_nested(e, "shot", "technique", "name"),
        "shot_first_time": get_nested(e, "shot", "first_time"),
        "shot_key_pass_id": get_nested(e, "shot", "key_pass_id"),
        "carry_end_x": carry_end_x,
        "carry_end_y": carry_end_y,
        "card": get_nested(e, "foul_committed", "card", "name")
        or get_nested(e, "bad_behaviour", "card", "name"),
        "substitution_replacement": get_nested(e, "substitution", "replacement", "name"),
        "substitution_replacement_id": get_nested(e, "substitution", "replacement", "id"),
        "player_off_permanent": get_nested(e, "player_off", "permanent"),
        "tactics_formation": get_nested(e, "tactics", "formation"),
        "tactics_lineup": (
            [
                {
                    "player_id": get_nested(p, "player", "id"),
                    "player": get_nested(p, "player", "name"),
                    "position": get_nested(p, "position", "name"),
                    "jersey_number": p.get("jersey_number"),
                }
                for p in lineup
            ]
            if isinstance(lineup, list)
            else None
        ),
        "related_events": e.get("related_events"),
    }


def normalize_events(
    raw_events: list[dict], match_id: int | None = None, include_raw: bool = False
) -> pd.DataFrame:
    """Flatten StatsBomb events into the FOOTNOL internal schema (one row per event).

    Events without a player, location or outcome are kept; the corresponding
    columns are ``NaN``/``None``. See ``EVENT_COLUMNS`` and the data dictionary.
    """
    if not isinstance(raw_events, list):
        raise DataLoadError(f"Expected a list of events, got {type(raw_events).__name__}")
    skipped = 0
    rows = []
    kept_raw = []
    for e in raw_events:
        if not isinstance(e, dict) or any(k not in e for k in REQUIRED_EVENT_KEYS):
            skipped += 1
            continue
        rows.append(_normalize_event(e, match_id))
        kept_raw.append(e)
    if skipped:
        logger.warning("match %s: skipped %d malformed events (missing %s)", match_id, skipped, REQUIRED_EVENT_KEYS)

    df = pd.DataFrame(rows, columns=EVENT_COLUMNS)
    for col in FLAG_COLUMNS:
        df[col] = df[col].astype("boolean").fillna(False).astype(bool)
    for col in ("minute", "second", "period", "index", "possession"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    for col in ("player_id", "team_id", "possession_team_id", "pass_recipient_id", "substitution_replacement_id",
                "tactics_formation"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    for col in ("duration", "pass_length", "pass_angle", "shot_xg"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    if include_raw:
        df["raw"] = kept_raw
    return df.sort_values(["period", "index"]).reset_index(drop=True)


def normalize_lineups(raw: list[dict], match_id: int | None = None) -> pd.DataFrame:
    """One row per player on each team sheet.

    ``started`` comes from the lineup ``positions`` spells (``start_reason ==
    "Starting XI"``). Older files may lack ``positions``; then ``started`` is
    ``<NA>``. Note: position spells can be inconsistent with events after red
    cards (see docs/DATASET_EXPLORATION.md), so minutes played are derived from
    events instead (``footnol.analytics.basic_metrics.player_minutes``).
    """
    rows = []
    for team in raw or []:
        for p in team.get("lineup", []):
            positions = p.get("positions")
            started: bool | None
            if positions is None:
                started = None
            else:
                started = any(s.get("start_reason") == "Starting XI" for s in positions)
            rows.append(
                {
                    "match_id": match_id,
                    "team_id": team.get("team_id"),
                    "team": team.get("team_name"),
                    "player_id": p.get("player_id"),
                    "player_name": p.get("player_name"),
                    "player_nickname": p.get("player_nickname"),
                    "display_name": p.get("player_nickname") or p.get("player_name"),
                    "jersey_number": p.get("jersey_number"),
                    "country": get_nested(p, "country", "name"),
                    "started": started,
                    "appeared": bool(positions) if positions is not None else None,
                    "first_position": get_nested(positions, 0, "position"),
                    "positions": positions,
                    "cards": [c.get("card_type") for c in p.get("cards", [])],
                }
            )
    df = pd.DataFrame(rows)
    if not df.empty:
        df["started"] = df["started"].astype("boolean")
        df["appeared"] = df["appeared"].astype("boolean")
    return df


def starting_lineups(events: pd.DataFrame) -> pd.DataFrame:
    """Starting XI per team from the ``Starting XI`` events (includes formation)."""
    xi = events[events["event_type"] == "Starting XI"]
    rows = [
        {"team": r.team, "team_id": r.team_id, "formation": r.tactics_formation, **p}
        for r in xi.itertuples()
        for p in as_list(r.tactics_lineup)
    ]
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Filtering
# --------------------------------------------------------------------------- #
def as_list(value: Any) -> list:
    """List-valued cell -> Python list. Handles lists, numpy arrays (Parquet round-trip) and missing values."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    return list(value)


def _as_set(value: Any) -> set | None:
    if value is None:
        return None
    if isinstance(value, (str, int, np.integer)):
        return {value}
    return set(value)


def filter_events(
    events: pd.DataFrame,
    event_type: str | Iterable[str] | None = None,
    team: str | Iterable[str] | None = None,
    player: str | Iterable[str] | None = None,
    period: int | Iterable[int] | None = None,
    require_location: bool = False,
) -> pd.DataFrame:
    """Filter normalised events. Each argument accepts a single value or a collection."""
    mask = pd.Series(True, index=events.index)
    for column, value in (("event_type", event_type), ("team", team), ("player", player), ("period", period)):
        values = _as_set(value)
        if values is not None:
            mask &= events[column].isin(values)
    if require_location:
        mask &= events["location_x"].notna() & events["location_y"].notna()
    return events[mask]


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
@dataclass
class ValidationReport:
    """Result of :func:`validate_events`: errors make data unusable, warnings need a look."""

    match_id: int | None
    n_events: int
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    missing_by_type: pd.DataFrame | None = None

    @property
    def ok(self) -> bool:
        return not self.errors


def validate_events(
    events: pd.DataFrame, lineups: pd.DataFrame | None = None, log: bool = True
) -> ValidationReport:
    """Basic integrity checks. Never silently drops data: it only reports."""
    match_id = int(events["match_id"].iloc[0]) if len(events) and pd.notna(events["match_id"].iloc[0]) else None
    report = ValidationReport(match_id=match_id, n_events=len(events))
    if events.empty:
        report.errors.append("no events")
        return report
    missing_cols = [c for c in EVENT_COLUMNS if c not in events]
    if missing_cols:
        report.errors.append(f"missing columns: {missing_cols}")
        return report
    if events["event_id"].duplicated().any():
        report.errors.append(f"{int(events['event_id'].duplicated().sum())} duplicate event ids")
    if events["event_type"].isna().any():
        report.errors.append(f"{int(events['event_type'].isna().sum())} events without a type")

    unexpected_periods = sorted(set(events["period"].dropna().astype(int)) - {1, 2, 3, 4, 5})
    if unexpected_periods:
        report.warnings.append(f"unexpected periods: {unexpected_periods}")
    teams = sorted(events["team"].dropna().unique())
    if len(teams) != 2:
        report.warnings.append(f"expected 2 teams, found {teams}")

    has_loc = events["location_x"].notna()
    out_x = has_loc & ~events["location_x"].between(0, PITCH_LENGTH)
    out_y = has_loc & ~events["location_y"].between(0, PITCH_WIDTH)
    n_out = int((out_x | out_y).sum())
    if n_out:
        report.warnings.append(f"{n_out} event locations outside the 120x80 pitch")

    if lineups is not None and not lineups.empty:
        lineup_teams = set(lineups["team"])
        if set(teams) - lineup_teams:
            report.warnings.append(f"event teams not in lineups: {sorted(set(teams) - lineup_teams)}")
        unknown_players = set(events["player_id"].dropna()) - set(lineups["player_id"])
        if unknown_players:
            report.warnings.append(f"{len(unknown_players)} event player ids not in lineups")

    report.missing_by_type = (
        events.assign(
            missing_player=events["player"].isna(),
            missing_location=events["location_x"].isna(),
            missing_outcome=events["outcome"].isna(),
        )
        .groupby("event_type")[["missing_player", "missing_location", "missing_outcome"]]
        .agg(["sum"])
        .droplevel(1, axis=1)
        .join(events.groupby("event_type").size().rename("n_events"))
        .sort_values("n_events", ascending=False)
    )
    if log:
        for msg in report.errors:
            logger.error("match %s: %s", match_id, msg)
        for msg in report.warnings:
            logger.warning("match %s: %s", match_id, msg)
    return report


# --------------------------------------------------------------------------- #
# Loader
# --------------------------------------------------------------------------- #
class StatsBombLoader:
    """Load StatsBomb Open Data with a local, repo-shaped cache.

    >>> loader = StatsBombLoader()                    # doctest: +SKIP
    >>> events = loader.events(3754171)               # doctest: +SKIP
    """

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        base_url: str = STATSBOMB_BASE_URL,
        allow_download: bool = True,
        timeout: float = 60.0,
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else STATSBOMB_RAW_DIR
        self.base_url = base_url.rstrip("/")
        self.allow_download = allow_download
        self.timeout = timeout

    # -- file access ------------------------------------------------------ #
    def path_for(self, relative_path: str) -> Path:
        return self.cache_dir / relative_path

    def is_cached(self, relative_path: str) -> bool:
        return self.path_for(relative_path).exists()

    def fetch(self, relative_path: str) -> Path:
        """Return the local path of ``relative_path``, downloading it if needed."""
        path = self.path_for(relative_path)
        if path.exists():
            return path
        if not self.allow_download:
            raise DataNotAvailableError(f"{relative_path} is not cached in {self.cache_dir} and downloads are disabled")
        url = f"{self.base_url}/{relative_path}"
        try:
            # validate: never cache a truncated/corrupt JSON file
            return download_file(url, path, timeout=self.timeout, validate=lambda p: json.loads(p.read_bytes()))
        except RemoteFileNotFound as exc:
            raise DataNotAvailableError(f"{relative_path} does not exist in StatsBomb Open Data (HTTP 404)") from exc
        except DownloadError as exc:
            raise DataLoadError(str(exc)) from exc
        except json.JSONDecodeError as exc:
            raise DataLoadError(f"Downloaded file is not valid JSON: {url}") from exc

    def _json(self, relative_path: str) -> Any:
        return read_json(self.fetch(relative_path))

    # -- raw JSON --------------------------------------------------------- #
    def competitions_raw(self) -> list[dict]:
        return self._json("competitions.json")

    def matches_raw(self, competition_id: int, season_id: int) -> list[dict]:
        return self._json(f"matches/{competition_id}/{season_id}.json")

    def events_raw(self, match_id: int) -> list[dict]:
        return self._json(f"events/{match_id}.json")

    def lineups_raw(self, match_id: int) -> list[dict]:
        return self._json(f"lineups/{match_id}.json")

    # -- normalised DataFrames ------------------------------------------- #
    def competitions(self) -> pd.DataFrame:
        return normalize_competitions(self.competitions_raw())

    def matches(self, competition_id: int, season_id: int) -> pd.DataFrame:
        return normalize_matches(self.matches_raw(competition_id, season_id))

    def events(self, match_id: int, include_raw: bool = False) -> pd.DataFrame:
        return normalize_events(self.events_raw(match_id), match_id=match_id, include_raw=include_raw)

    def lineups(self, match_id: int) -> pd.DataFrame:
        return normalize_lineups(self.lineups_raw(match_id), match_id=match_id)

    def team_matches(self, team: str, competition_id: int, season_id: int) -> pd.DataFrame:
        """Matches of one team in a competition-season (exact team-name match)."""
        m = self.matches(competition_id, season_id)
        return m[(m["home_team"] == team) | (m["away_team"] == team)].reset_index(drop=True)
