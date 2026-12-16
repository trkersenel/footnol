"""Pitch geometry of a possession's start, and directional outcomes (Day 7).

Facts this module relies on (checked against the possession code and the data, docs/DAY7_PLAN.md §1):

* All of a possession's own events are in the possession team's frame (StatsBomb: attacking left to
  right, x in [0, 120], y in [0, 80]). Opponent events are mirrored with :func:`normalize_xy`.
* ``path_net_progression = end_x - start_x = forward_distance - backward_distance``, so
  ``path_directness = (end_x - start_x) / path_length`` is bounded above by ``(120 - start_x) /
  path_length``: where a possession starts constrains how direct it can be.

Geometry features are restricted (natural) cubic splines (Harrell's parameterisation) whose knots are
learned from **training** possessions only, or fixed-width location bins. No polynomials.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

PITCH_X, PITCH_Y = 120.0, 80.0
GOAL = (120.0, 40.0)
CHANNEL_EDGES = (80 / 3, 160 / 3)
AVAILABLE_X_CAP = 115.0                 # available-space denominator 120 - start_x is at least 5 yd
SHORT_PATH_YD = 1.0                     # paths shorter than this are flagged (ratio outcomes are noisy)

# Harrell's default knot percentiles for restricted cubic splines.
KNOT_QUANTILES = {
    3: (0.10, 0.50, 0.90),
    4: (0.05, 0.35, 0.65, 0.95),
    5: (0.05, 0.275, 0.50, 0.725, 0.95),
    6: (0.05, 0.23, 0.41, 0.59, 0.77, 0.95),
    7: (0.025, 0.1833, 0.3417, 0.50, 0.6583, 0.8167, 0.975),
}

OUTCOME_DEFINITIONS = {
    "path_directness": "(end_x - start_x) / path_length",
    "straightness": "hypot(end_x - start_x, end_y - start_y) / path_length, in [0, 1]",
    "forward_share": "forward_distance / path_length (sum of positive x-steps over path length)",
    "backward_share": "backward_distance / path_length (sum of negative x-steps over path length)",
    "path_net_progression": "end_x - start_x (yd), bounded by -start_x and 120 - start_x",
    "vertical_speed": "net progression / max(duration, 1 s), winsorised at Day 5's frozen training limits (yd/s)",
    "available_space_use": "(end_x - start_x) / (120 - min(start_x, 115))",
}


# --- coordinates -----------------------------------------------------------------------------------
def normalize_xy(x, y, flip):
    """Into the possession team's attacking frame: events of the other team are rotated 180 degrees
    (x -> 120 - x, y -> 80 - y). Missing values stay missing. ``flip`` may be a bool or an array."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    flip = np.broadcast_to(np.asarray(flip, dtype=bool), x.shape)
    return np.where(flip, PITCH_X - x, x), np.where(flip, PITCH_Y - y, y)


def pitch_check(df: pd.DataFrame, columns=("start_x", "start_y", "end_x", "end_y")) -> dict:
    """Missing and out-of-pitch counts per coordinate column (nothing is filled or clipped)."""
    out = {}
    for c in columns:
        v = df[c].astype(float)
        lim = PITCH_X if c.endswith("_x") else PITCH_Y
        out[c] = {"missing": int(v.isna().sum()), "outside": int(((v < 0) | (v > lim)).sum())}
    return out


def channel(y) -> np.ndarray:
    """left / centre / right from the possession team's view (y at 26.67 / 53.33); NaN stays missing."""
    y = np.asarray(y, dtype=float)
    out = np.where(y < CHANNEL_EDGES[0], "left", np.where(y < CHANNEL_EDGES[1], "centre", "right")).astype(object)
    out[np.isnan(y)] = None
    return out


def x_bin(x, width: float) -> np.ndarray:
    """Left edge of a fixed-width x bin, [k*width, (k+1)*width); x = 120 goes to the last bin."""
    x = np.asarray(x, dtype=float)
    b = np.floor(np.minimum(x, PITCH_X - 1e-9) / width) * width
    return np.where(np.isnan(x), np.nan, b)


def location_cell(df: pd.DataFrame, width: float, with_channel: bool = True, x: str = "start_x",
                  y: str = "start_y") -> pd.Series:
    xb = x_bin(df[x], width)
    lab = pd.Series([f"x{b:05.1f}" if not np.isnan(b) else None for b in xb], index=df.index, dtype=object)
    if with_channel:
        lab = lab + "/" + pd.Series(channel(df[y]), index=df.index)
    return lab


# --- outcomes --------------------------------------------------------------------------------------
def add_geometry_outcomes(p: pd.DataFrame) -> pd.DataFrame:
    """Alternative directional outcomes. Ratios are NaN when ``path_length <= 0``; ``short_path`` flags
    paths under SHORT_PATH_YD. Requires the Day 2-5 possession columns."""
    need = {"start_x", "start_y", "end_x", "end_y", "path_length", "forward_distance", "backward_distance",
            "path_net_progression"}
    missing = need - set(p.columns)
    if missing:
        raise KeyError(f"possessions lack {sorted(missing)}")
    out = p.copy()
    length = out["path_length"].where(out["path_length"] > 0)
    dx, dy = out["end_x"] - out["start_x"], out["end_y"] - out["start_y"]
    out["straightness"] = np.hypot(dx, dy) / length
    out["forward_share"] = out["forward_distance"] / length
    out["backward_share"] = out["backward_distance"] / length
    out["available_space_use"] = dx / (PITCH_X - out["start_x"].clip(upper=AVAILABLE_X_CAP))
    out["short_path"] = out["path_length"] < SHORT_PATH_YD
    out["distance_to_goal"] = np.hypot(GOAL[0] - out["start_x"], GOAL[1] - out["start_y"])
    out["goal_angle"] = np.degrees(np.arctan2(np.abs(out["start_y"] - GOAL[1]), GOAL[0] - out["start_x"]))
    return out


# --- spline and bin features -----------------------------------------------------------------------
def rcs(x, knots) -> np.ndarray:
    """Restricted cubic spline basis (Harrell): x plus k - 2 non-linear terms, linear beyond the outer
    knots. Non-linear terms are divided by (t_k - t_1)^2 for numerical conditioning."""
    t = np.asarray(knots, dtype=float)
    k = len(t)
    if k < 3 or np.any(np.diff(t) <= 0):
        raise ValueError(f"need >= 3 strictly increasing knots, got {t}")
    x = np.asarray(x, dtype=float)
    if np.isnan(x).any():
        raise ValueError("missing values in a spline variable: not imputed")

    def pos3(v):
        return np.clip(v, 0, None) ** 3

    scale = (t[-1] - t[0]) ** 2
    cols = [x]
    for j in range(k - 2):
        cols.append((pos3(x - t[j]) - pos3(x - t[k - 2]) * (t[k - 1] - t[j]) / (t[k - 1] - t[k - 2])
                     + pos3(x - t[k - 1]) * (t[k - 2] - t[j]) / (t[k - 1] - t[k - 2])) / scale)
    return np.column_stack(cols)


class Spline:
    """RCS of one column with knots at training quantiles."""

    def __init__(self, column: str, n_knots: int):
        if n_knots not in KNOT_QUANTILES:
            raise ValueError(f"n_knots must be one of {sorted(KNOT_QUANTILES)}")
        self.column, self.n_knots = column, n_knots

    def fit(self, train: pd.DataFrame) -> Spline:
        self.knots_ = np.quantile(train[self.column].astype(float), KNOT_QUANTILES[self.n_knots])
        if np.any(np.diff(self.knots_) <= 0):
            raise ValueError(f"tied knots for {self.column}: {self.knots_}")
        return self

    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
        X = rcs(df[self.column], self.knots_)
        return X, [f"rcs({self.column})[{j}]" for j in range(X.shape[1])]


class Tensor:
    """Products of two splines' columns (an x-by-y interaction surface)."""

    def __init__(self, a: Spline, b: Spline):
        self.a, self.b = a, b

    def fit(self, train):
        self.a.fit(train)
        self.b.fit(train)
        return self

    def transform(self, df):
        A, na = self.a.transform(df)
        B, nb = self.b.transform(df)
        cols = [A[:, i] * B[:, j] for i in range(A.shape[1]) for j in range(B.shape[1])]
        return np.column_stack(cols), [f"{p}*{q}" for p in na for q in nb]


class Bins:
    """One-hot location cells (fixed edges). Cells with fewer than ``min_train`` training possessions,
    and cells never seen in training, are pooled into one ``sparse`` level; the most frequent training
    cell is the reference."""

    def __init__(self, width: float, with_channel: bool = True, min_train: int = 30, x: str = "start_x",
                 y: str = "start_y"):
        self.width, self.with_channel, self.min_train, self.x, self.y = width, with_channel, min_train, x, y

    def _cells(self, df):
        return location_cell(df, self.width, self.with_channel, self.x, self.y)

    def fit(self, train):
        n = self._cells(train).value_counts()
        self.levels_ = sorted(n[n >= self.min_train].index)
        self.reference_ = n.idxmax()
        self.pooled_ = int(n[n < self.min_train].sum())
        return self

    def transform(self, df):
        c = self._cells(df).where(lambda s: s.isin(self.levels_), "sparse").to_numpy()
        if not self.pooled_ and (c == "sparse").any():
            raise ValueError("location cells absent from training and no sparse level to pool them into")
        levels = [lv for lv in self.levels_ if lv != self.reference_] + (["sparse"] if self.pooled_ else [])
        X = np.column_stack([c == lv for lv in levels]).astype(float)
        return X, [f"cell[{lv}]" for lv in levels]


class Geometry:
    """A list of fitted feature blocks; ``fit`` on training rows, ``transform`` anywhere."""

    def __init__(self, blocks):
        self.blocks = list(blocks)

    def fit(self, train: pd.DataFrame) -> Geometry:
        for b in self.blocks:
            b.fit(train)
        self.fitted_ = True
        return self

    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
        if not getattr(self, "fitted_", False):
            raise RuntimeError("fit the geometry on training possessions first")
        parts = [b.transform(df) for b in self.blocks]
        return np.column_stack([p[0] for p in parts]), [n for p in parts for n in p[1]]


def geometry(name: str) -> Geometry:
    """Pre-specified geometry representations (docs/DAY7_PLAN.md §3)."""
    specs = {
        "G": lambda: [Spline("start_x", 5), Spline("start_y", 4)],
        "G_x_only": lambda: [Spline("start_x", 5)],
        "G_3knots": lambda: [Spline("start_x", 3), Spline("start_y", 3)],
        "G_4knots": lambda: [Spline("start_x", 4), Spline("start_y", 4)],
        "G_7knots": lambda: [Spline("start_x", 7), Spline("start_y", 4)],
        "G_interaction": lambda: [Spline("start_x", 5), Spline("start_y", 4),
                                  Tensor(Spline("start_x", 3), Spline("start_y", 3))],
        "G_regain_xy": lambda: [Spline("regain_x", 5), Spline("regain_y", 4)],
        "G_polar": lambda: [Spline("distance_to_goal", 5), Spline("goal_angle", 4)],
        "G_bins5": lambda: [Bins(5.0)],
        "G_bins10": lambda: [Bins(10.0)],
    }
    if name not in specs:
        raise KeyError(f"unknown geometry {name!r}; choose from {sorted(specs)}")
    return Geometry(specs[name]())


# --- frozen artifacts --------------------------------------------------------------------------------
def hash_tree(folders) -> dict[str, str]:
    """SHA-256 of every file under the given folders (relative path -> digest)."""
    out = {}
    for folder in folders:
        folder = Path(folder)
        for f in sorted(folder.rglob("*")) if folder.exists() else []:
            if f.is_file():
                out[str(f)] = hashlib.sha256(f.read_bytes()).hexdigest()
    return out


def assert_unchanged(before: dict[str, str], after: dict[str, str]) -> None:
    changed = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
    if changed:
        raise RuntimeError(f"frozen artifacts changed: {changed[:5]}")


def assert_outside(out_dir, protected) -> None:
    """Refuse an output folder inside (or equal to) a protected folder."""
    out = Path(out_dir).resolve()
    for p in protected:
        p = Path(p).resolve()
        if out == p or p in out.parents:
            raise ValueError(f"output folder {out} is inside protected {p}")
