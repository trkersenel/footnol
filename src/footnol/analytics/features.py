"""Possession feature table for pattern discovery (Day 2, section 7).

One row per possession, columns split into four explicit groups:

* ``ID_COLUMNS``: keys and context, never features.
* ``NUMERICAL_FEATURES`` / ``CATEGORICAL_FEATURES``: describe *how the possession
  was played* and are suitable for unsupervised clustering.
* ``OUTCOME_ADJACENT``: end location and furthest x. They are legitimate
  descriptors, but a shot almost always ends near goal, so they partly encode
  the outcome. They are kept separate and excluded from the default clustering set.
* ``LABEL_COLUMNS``: outcomes (shot, goal, xG, end reason). Never fed to
  clustering; used only afterwards to *interpret* clusters.

Missing values are explicit: ratios are NaN when a possession has no passes,
and ``clustering_matrix`` adds a ``no_passes`` indicator instead of pretending
the ratio is 0. No machine-learning dependency is needed to build the table.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from footnol.analytics.possession_analysis import add_derived

FEATURE_SET_VERSION = "1.0"

ID_COLUMNS = ["match_id", "possession", "team", "period", "start_clock_s"]
NUMERICAL_FEATURES = [
    "start_x", "start_y", "n_passes", "n_completed_passes", "pass_completion_ratio", "forward_pass_ratio",
    "duration_s", "net_progression_x", "width_y", "n_players", "n_carries", "n_dribbles",
]
CATEGORICAL_FEATURES = ["start_zone", "start_third", "play_pattern", "start_event_type", "from_restart", "is_counter"]
OUTCOME_ADJACENT = ["end_x", "end_y", "end_zone", "max_x", "furthest_third"]
LABEL_COLUMNS = ["outcome", "end_reason", "has_shot", "n_goals", "has_goal", "n_shots", "xg", "reached_attacking_third"]

# Right-skewed, non-negative counts and durations: log1p before standardising.
LOG_FEATURES = ["n_passes", "n_completed_passes", "duration_s", "n_players", "n_carries", "n_dribbles"]
RATIO_FEATURES = ["pass_completion_ratio", "forward_pass_ratio"]


def build_feature_table(possessions: pd.DataFrame) -> pd.DataFrame:
    """Feature table with the column groups above (in that order)."""
    p = add_derived(possessions)
    p["pass_completion_ratio"] = p["n_completed_passes"] / p["n_passes"].where(p["n_passes"] > 0)
    cols = ID_COLUMNS + NUMERICAL_FEATURES + CATEGORICAL_FEATURES + OUTCOME_ADJACENT + LABEL_COLUMNS
    missing = [c for c in cols if c not in p]
    if missing:
        raise KeyError(f"possession table lacks columns {missing}: rerun scripts/process_season.py")
    table = p[cols].copy()
    for c in ("start_zone", "start_third", "play_pattern", "start_event_type", "end_zone", "furthest_third"):
        table[c] = table[c].astype("category")
    return table.reset_index(drop=True)


def clustering_matrix(table: pd.DataFrame, numerical: list[str] | None = None) -> pd.DataFrame:
    """Numeric matrix ready for distance-based clustering (no labels, no outcome-adjacent columns).

    Scaling, in order:
    1. ``log1p`` for skewed counts/durations (a 30-pass spell should not dominate distances);
    2. z-score every column (mean 0, sd 1), so metres, seconds and counts weigh comparably;
    3. ratios undefined for pass-less possessions -> set to 0 (= the mean after z-scoring)
       and flagged by a ``no_passes`` 0/1 column, so missingness is visible to the algorithm.
    """
    numerical = numerical or NUMERICAL_FEATURES
    leak = set(numerical) & set(OUTCOME_ADJACENT + LABEL_COLUMNS)
    if leak:
        raise ValueError(f"outcome information in clustering features: {sorted(leak)}")
    X = table[numerical].astype(float).copy()
    for c in set(LOG_FEATURES) & set(numerical):
        X[c] = np.log1p(X[c])
    X = (X - X.mean()) / X.std(ddof=0).replace(0, 1)
    no_passes = table["n_passes"].eq(0)
    if set(RATIO_FEATURES) & set(numerical):
        X["no_passes"] = no_passes.astype(float)
        X[list(set(RATIO_FEATURES) & set(numerical))] = X[list(set(RATIO_FEATURES) & set(numerical))].fillna(0.0)
    if X.isna().any().any():
        raise ValueError(f"unexpected missing values in {X.columns[X.isna().any()].tolist()}")
    return X


def redundant_pairs(table: pd.DataFrame, threshold: float = 0.8, columns: list[str] | None = None) -> pd.DataFrame:
    """Feature pairs with |Spearman rho| >= threshold (candidates to drop or merge)."""
    columns = columns or NUMERICAL_FEATURES + ["max_x"]
    rho = table[columns].astype(float).corr(method="spearman")
    rows = [{"feature_a": a, "feature_b": b, "spearman_rho": rho.loc[a, b]}
            for i, a in enumerate(columns) for b in columns[i + 1:] if abs(rho.loc[a, b]) >= threshold]
    return pd.DataFrame(rows, columns=["feature_a", "feature_b", "spearman_rho"]).sort_values(
        "spearman_rho", key=abs, ascending=False).reset_index(drop=True)
