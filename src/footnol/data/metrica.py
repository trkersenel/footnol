"""Metrica Sports sample tracking data (exploration only, Day 1).

This module is deliberately **separate from the StatsBomb loader**: the Metrica
sample games are anonymised and are not the same matches as any StatsBomb
game, so the two sources must never be joined (project rule #4).

Format of the CSV games (Sample_Game_1 and _2), verified on the files:
* Three header rows: team label, jersey number, column names
  (``Period, Frame, Time [s], Player11, , Player1, , ..., Ball, ``).
  Each player/ball occupies two columns (x, y); the second is unnamed.
* One row per frame at 25 Hz (``Time [s]`` advances by 0.04 s).
* Coordinates are normalised to [0, 1] on each axis, origin top-left,
  (0.5, 0.5) = kick-off spot; the pitch is 105 x 68 m (Metrica README).
* Players not on the pitch (unused substitutes, players subbed off) are NaN.
* Teams switch ends at half-time: coordinates are **not** normalised to an
  attacking direction (unlike StatsBomb events).
* The events CSV references frames (``Start Frame``/``End Frame``), which is how
  events and tracking are synchronised.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from footnol.data.download import download_file
from footnol.paths import METRICA_RAW_DIR

logger = logging.getLogger(__name__)

METRICA_BASE_URL = "https://raw.githubusercontent.com/metrica-sports/sample-data/master/data"
PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0
FRAME_RATE_HZ = 25


def fetch_sample_game(game: int = 1, cache_dir: Path | None = None) -> dict[str, Path]:
    """Download (once) the CSV files of Metrica sample game 1 or 2."""
    if game not in (1, 2):
        raise ValueError("only CSV sample games 1 and 2 are supported (game 3 uses the EPTS/FIFA format)")
    cache_dir = cache_dir or METRICA_RAW_DIR
    name = f"Sample_Game_{game}"
    files = {
        "events": f"{name}_RawEventsData.csv",
        "home": f"{name}_RawTrackingData_Home_Team.csv",
        "away": f"{name}_RawTrackingData_Away_Team.csv",
    }
    paths = {}
    for key, filename in files.items():
        path = cache_dir / name / filename
        if not path.exists():
            download_file(f"{METRICA_BASE_URL}/{name}/{filename}", path, timeout=300)
        paths[key] = path
    return paths


def read_tracking(path: str | Path) -> pd.DataFrame:
    """Parse a Metrica tracking CSV into tidy column names.

    Returns columns ``period, frame, time_s, <Team>_<jersey>_x, <Team>_<jersey>_y,
    ..., ball_x, ball_y`` indexed by ``frame``.
    """
    path = Path(path)
    with path.open(encoding="utf-8") as fh:
        team_row = fh.readline().strip().split(",")
        jersey_row = fh.readline().strip().split(",")
        name_row = fh.readline().strip().split(",")
    team = next((t for t in team_row if t), "Unknown")
    columns = ["period", "frame", "time_s"]
    for i in range(3, len(name_row) - 1, 2):
        label = name_row[i]
        if label == "Ball":
            columns += ["ball_x", "ball_y"]
        elif label.startswith("Player"):
            jersey = jersey_row[i] or label.removeprefix("Player")
            columns += [f"{team}_{jersey}_x", f"{team}_{jersey}_y"]
        else:
            raise ValueError(f"unexpected tracking column {label!r} in {path}")
    df = pd.read_csv(path, skiprows=3, header=None, names=columns)
    return df.set_index("frame")


def read_events(path: str | Path) -> pd.DataFrame:
    """Parse the Metrica events CSV with snake_case column names."""
    df = pd.read_csv(path)
    df.columns = [c.lower().replace(" [s]", "_s").replace(" ", "_") for c in df.columns]
    return df


def player_columns(tracking: pd.DataFrame) -> list[str]:
    """Player prefixes (e.g. ``Home_9``) present in a tracking frame."""
    return [c[:-2] for c in tracking.columns if c.endswith("_x") and not c.startswith("ball")]


def to_metres(x, y, length: float = PITCH_LENGTH_M, width: float = PITCH_WIDTH_M):
    """Normalised Metrica coordinates -> metres, keeping the top-left origin."""
    return np.asarray(x, dtype=float) * length, np.asarray(y, dtype=float) * width


def attacks_left_to_right(tracking: pd.DataFrame, period: int) -> bool:
    """Infer a team's direction in a period from its mean x in the period's first frame.

    A team starts each half in its own half, so a mean x < 0.5 means it
    defends the left goal and attacks towards x = 1.
    """
    first = tracking[tracking["period"] == period].iloc[0]
    xs = [first[f"{p}_x"] for p in player_columns(tracking)]
    return float(np.nanmean(xs)) < 0.5


def normalise_direction(tracking: pd.DataFrame) -> pd.DataFrame:
    """Rotate periods where the team attacks right->left by 180 degrees, so the
    team always attacks left->right (the StatsBomb convention). Ball included."""
    out = tracking.copy()
    xy_cols = [c for c in out.columns if c.endswith(("_x", "_y"))]
    for period in sorted(out["period"].dropna().unique()):
        if not attacks_left_to_right(tracking, int(period)):
            mask = out["period"] == period
            out.loc[mask, xy_cols] = 1.0 - out.loc[mask, xy_cols]
    return out


def team_shape(tracking: pd.DataFrame, exclude: tuple[str, ...] = ()) -> pd.DataFrame:
    """Per frame: team length (x-spread) and width (y-spread) in metres,
    measured between the outermost outfield players (``exclude`` the goalkeeper)."""
    players = [p for p in player_columns(tracking) if p not in exclude]
    xs = tracking[[f"{p}_x" for p in players]] * PITCH_LENGTH_M
    ys = tracking[[f"{p}_y" for p in players]] * PITCH_WIDTH_M
    return pd.DataFrame({
        "period": tracking["period"],
        "length_m": xs.max(axis=1) - xs.min(axis=1),
        "width_m": ys.max(axis=1) - ys.min(axis=1),
        "players_tracked": xs.notna().sum(axis=1),
    })


def goalkeeper(tracking: pd.DataFrame) -> str:
    """The player whose mean |x - 0.5| is largest in period 1 (closest to a goal)."""
    p1 = tracking[tracking["period"] == 1]
    dist = {p: (p1[f"{p}_x"] - 0.5).abs().mean() for p in player_columns(tracking)}
    return max(dist, key=lambda k: -1 if np.isnan(dist[k]) else dist[k])
