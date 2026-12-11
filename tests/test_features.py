"""Possession feature table: column groups, missing values, leakage guard, scaling."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from footnol.analytics import features as F
from footnol.analytics.possessions import extract_possessions
from footnol.data.loader import normalize_events


@pytest.fixture
def table(raw_events) -> pd.DataFrame:
    return F.build_feature_table(extract_possessions(normalize_events(raw_events, match_id=1)))


def test_column_groups_are_disjoint_and_ordered(table):
    groups = [F.ID_COLUMNS, F.NUMERICAL_FEATURES, F.CATEGORICAL_FEATURES, F.OUTCOME_ADJACENT, F.LABEL_COLUMNS]
    flat = [c for g in groups for c in g]
    assert len(flat) == len(set(flat))
    assert list(table.columns) == flat


def test_ratios_are_nan_without_passes(table):
    no_pass = table["n_passes"] == 0                          # possession 4 (Away, period 2) has no passes
    assert no_pass.any()
    assert table.loc[no_pass, ["pass_completion_ratio", "forward_pass_ratio"]].isna().all().all()
    p1 = table.set_index("possession").loc[1]
    assert p1.pass_completion_ratio == pytest.approx(0.5) and p1.forward_pass_ratio == pytest.approx(1.0)


def test_clustering_matrix_scales_and_flags_missing(table):
    X = F.clustering_matrix(table)
    assert not X.isna().any().any()
    assert "no_passes" in X and X["no_passes"].sum() == (table["n_passes"] == 0).sum()
    assert np.allclose(X.drop(columns="no_passes").mean(), 0, atol=1e-9)
    assert not set(X.columns) & set(F.LABEL_COLUMNS + F.OUTCOME_ADJACENT)


def test_clustering_matrix_rejects_outcome_features(table):
    with pytest.raises(ValueError, match="outcome information"):
        F.clustering_matrix(table, numerical=["n_passes", "max_x"])
    with pytest.raises(ValueError, match="outcome information"):
        F.clustering_matrix(table, numerical=["xg"])


def test_redundant_pairs():
    df = pd.DataFrame({c: np.arange(10.0) for c in F.NUMERICAL_FEATURES + ["max_x"]})
    df["start_y"] = np.random.default_rng(1).permutation(np.arange(10.0))
    pairs = F.redundant_pairs(df)
    assert not ((pairs["feature_a"] == "start_y") | (pairs["feature_b"] == "start_y")).any()
    assert (pairs["spearman_rho"].abs() >= 0.8).all()
