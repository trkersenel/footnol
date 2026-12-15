"""Open-play directness measures (Day 5). Definitions and the analysis plan are fixed here before
team-level results were computed (see docs/DIRECTNESS_METHODOLOGY.md).

All measures use the ordered ball path of the possession team (pipeline >= 2.8): each own on-ball
event's location, then its end if the ball got there (completed-pass end, carry end).

Primary outcome
    ``path_directness`` = net forward progression along the path / total path length, in [-1, 1].
    1 = every metre of ball movement went straight toward the opponent's goal; 0 = as much forward as
    backward; negative = the ball ended nearer the own goal. Scale-free: it does not grow with
    possession length or with how far the possession got, and it needs no learned parameter.

Secondary outcomes
    ``vertical_speed`` = net forward progression / duration (yd/s; duration floored at 1 s; winsorised
    at the 1st/99th percentile of *training* possessions) - directness in time.
    ``forward_pass_ratio`` = forward pass attempts / pass attempts - directness of pass choice.

Descriptive dimension (not directness)
    ``n_passes`` (possession length). Length and directness are related (rho -0.48 with the primary on
    training matches) but are different things; length is reported, never folded into the score.

Not used as inputs: goals, shots, xG, possession outcome, end location (``end_x``), final-third
entries. They may be described afterwards.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

PRIMARY_OUTCOME = "path_directness"
SECONDARY_OUTCOMES = ("vertical_speed", "forward_pass_ratio")
DESCRIPTIVE_DIMENSIONS = ("n_passes",)
DURATION_FLOOR_S = 1.0
WINSOR_QUANTILES = (0.01, 0.99)

# Components examined (definitions, distributions, correlations) before choosing the outcomes.
COMPONENTS = {
    "path_directness": "path net progression / path length",
    "vertical_speed": "path net progression / duration (yd/s)",
    "tempo": "forward path distance / duration (yd/s)",
    "forward_pass_ratio": "forward pass attempts / pass attempts",
    "progression_per_pass": "path net progression / pass attempts (yd)",
    "path_net_progression": "x of last path point - x of first path point (yd)",
    "forward_distance": "sum of forward x steps (yd)",
    "backward_distance": "sum of backward x steps (yd)",
    "log_passes": "log(1 + pass attempts)",
    "log_duration": "log(1 + duration s)",
    "mean_pass_length": "mean pass length (yd)",
    "start_x": "x of the first own on-ball event",
    "end_x": "x of the last own on-ball event (outcome-adjacent, description only)",
}
FORBIDDEN_IN_SCORE = frozenset({"has_shot", "n_shots", "xg", "has_goal", "n_goals", "outcome", "end_reason",
                                "end_x", "end_y", "max_x", "n_final_third_entries", "reached_attacking_third"})

# Composite index (approach A) and its alternative weightings, for sensitivity only.
COMPOSITE_PARTS = ("path_directness", "vertical_speed", "forward_pass_ratio")
COMPOSITE_WEIGHTS = {
    "equal": (1 / 3, 1 / 3, 1 / 3),
    "path_heavy": (0.5, 0.25, 0.25),
    "speed_heavy": (0.25, 0.5, 0.25),
    "pass_choice_heavy": (0.25, 0.25, 0.5),
}
# PCA (approach B) on these standardized training columns, for comparison only.
PCA_COLUMNS = ("path_directness", "vertical_speed", "tempo", "forward_pass_ratio", "progression_per_pass",
               "log_passes", "log_duration", "mean_pass_length", "start_x")


def add_directness(possessions: pd.DataFrame) -> pd.DataFrame:
    """Raw (unwinsorised) components. ``path_directness`` is NaN when the path has length 0."""
    need = {"path_net_progression", "path_length", "duration_s", "n_passes", "n_forward_passes",
            "forward_distance"}
    missing = need - set(possessions.columns)
    if missing:
        raise KeyError(f"possessions lack {sorted(missing)} (pipeline >= 2.8)")
    p = possessions.copy()
    dur = p["duration_s"].clip(lower=DURATION_FLOOR_S)
    p["path_directness"] = p["path_net_progression"] / p["path_length"].where(p["path_length"] > 0)
    p["vertical_speed_raw"] = p["path_net_progression"] / dur
    p["tempo"] = p["forward_distance"] / dur
    p["forward_pass_ratio"] = p["n_forward_passes"] / p["n_passes"].where(p["n_passes"] > 0)
    p["progression_per_pass"] = p["path_net_progression"] / p["n_passes"].where(p["n_passes"] > 0)
    p["log_passes"] = np.log1p(p["n_passes"])
    p["log_duration"] = np.log1p(p["duration_s"])
    return p


def winsor_limits(train: pd.DataFrame, column: str = "vertical_speed_raw",
                  quantiles=WINSOR_QUANTILES) -> tuple[float, float]:
    """Winsorisation limits, fitted on training possessions only."""
    lo, hi = train[column].quantile(list(quantiles))
    return float(lo), float(hi)


def apply_winsor(df: pd.DataFrame, limits: tuple[float, float], source: str = "vertical_speed_raw",
                 target: str = "vertical_speed") -> pd.DataFrame:
    return df.assign(**{target: df[source].clip(*limits)})


def check_score_inputs(columns) -> None:
    leak = sorted(set(columns) & FORBIDDEN_IN_SCORE)
    if leak:
        raise ValueError(f"outcome information in a directness score: {leak}")


class Composite:
    """Weighted mean of z-scored parts; means and SDs fitted on training possessions only."""

    def __init__(self, weights=COMPOSITE_WEIGHTS["equal"], parts=COMPOSITE_PARTS):
        check_score_inputs(parts)
        if len(weights) != len(parts) or not np.isclose(sum(weights), 1.0):
            raise ValueError("weights must match the parts and sum to 1")
        self.parts, self.weights = tuple(parts), np.asarray(weights, dtype=float)

    def fit(self, train: pd.DataFrame) -> Composite:
        X = train[list(self.parts)].astype(float)
        if X.isna().any().any():
            raise ValueError("missing values in composite parts")
        self.mean_, self.std_ = X.mean().to_numpy(), X.std(ddof=0).to_numpy()
        return self

    def transform(self, df: pd.DataFrame) -> pd.Series:
        z = (df[list(self.parts)].astype(float).to_numpy() - self.mean_) / self.std_
        return pd.Series(z @ self.weights, index=df.index)


def pca_loadings(train: pd.DataFrame, columns=PCA_COLUMNS, n_components: int = 3) -> tuple[pd.DataFrame, np.ndarray]:
    """PCA on z-scored training columns: loadings (columns x components) and explained variance ratio."""
    check_score_inputs(columns)
    X = train[list(columns)].astype(float)
    if X.isna().any().any():
        raise ValueError("missing values in PCA columns")
    Z = (X - X.mean()) / X.std(ddof=0)
    pca = PCA(n_components=n_components, random_state=0).fit(Z.to_numpy())
    load = pd.DataFrame(pca.components_.T, index=list(columns), columns=[f"PC{i + 1}" for i in range(n_components)])
    # sign convention: PC loads positively on the primary outcome
    sign = np.sign(load.loc["path_directness"]).replace(0, 1)
    return load * sign, pca.explained_variance_ratio_
