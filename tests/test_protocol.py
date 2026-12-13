"""Day 4: three-way match split, validation-only selection and the final-test lock."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from footnol.analytics import protocol as P
from tests.test_clustering import synthetic_possessions

A = ["start_x", "n_passes", "tempo", "forward_pass_ratio", "mean_pass_length", "central_share", "carry_share"]


def double_round_robin(n_teams: int = 20) -> pd.DataFrame:
    """A league calendar like the Premier League's: every pair twice, one round per week."""
    teams = [f"T{i:02d}" for i in range(n_teams)]
    rot, rows, day = teams[1:], [], pd.Timestamp("2015-08-08")
    for leg in range(2):
        for _ in range(n_teams - 1):
            line = [teams[0], *rot]
            for i in range(n_teams // 2):
                h, a = line[i], line[-1 - i]
                rows.append((h, a) if leg == 0 else (a, h))
            rot = rot[-1:] + rot[:-1]
    for i, (h, a) in enumerate(rows):
        rows[i] = {"match_id": 5000 + i, "match_date": day + pd.Timedelta(days=7 * (i // (n_teams // 2))),
                   "home_team": h, "away_team": a}
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def league():
    return double_round_robin()


def test_split_is_deterministic_complete_and_60_20_20(league):
    a, b = P.three_way_match_split(league), P.three_way_match_split(league)
    assert a.equals(b)
    assert len(a) == 380 and a["match_id"].is_unique
    assert a["split"].value_counts().to_dict() == {"train": 228, "validation": 76, "test": 76}
    c = P.three_way_match_split(league, seed=1)
    assert not a["split"].equals(c["split"])


def test_no_match_in_two_splits_and_every_split_spans_the_season(league):
    a = P.three_way_match_split(league)
    ids = {s: set(P.split_ids(a, s)) for s in P.SPLITS}
    assert not ids["train"] & ids["validation"] and not ids["train"] & ids["test"] and not ids["validation"] & ids["test"]
    months = a.assign(m=a["match_date"].dt.to_period("M")).groupby("split")["m"].nunique()
    assert months.min() == a["match_date"].dt.to_period("M").nunique()


def test_every_team_is_represented_in_every_split(league):
    rep = P.team_representation(P.three_way_match_split(league))
    assert rep.sum(axis=1).eq(38).all()
    assert rep["validation"].between(6, 10).all() and rep["test"].between(6, 10).all()


def test_split_input_errors(league):
    with pytest.raises(KeyError, match="home_team"):
        P.three_way_match_split(league.drop(columns="home_team"))
    with pytest.raises(ValueError, match="at least 3"):
        P.three_way_match_split(league.head(2))
    bad = P.three_way_match_split(league)
    bad.loc[0, "split"] = "holdout"
    with pytest.raises(ValueError, match="unknown split"):
        P.check_split(bad)
    dup = pd.concat([bad.head(1).assign(split="train"), bad.head(1).assign(split="test")])
    with pytest.raises(ValueError, match="more than one split"):
        P.check_split(dup)


def _possessions_for(league_split: pd.DataFrame) -> pd.DataFrame:
    df = synthetic_possessions(n_matches=40, per_match=40)
    ids = league_split["match_id"].iloc[:40].to_numpy()
    return df.assign(match_id=df["match_id"].map(dict(zip(sorted(df["match_id"].unique()), ids, strict=True))))


def test_selection_data_never_contains_test_matches(league):
    a = P.three_way_match_split(league)
    df = _possessions_for(a)
    train, val = P.selection_data(df, a)
    test_ids = set(P.split_ids(a, "test"))
    assert not set(train["match_id"]) & test_ids and not set(val["match_id"]) & test_ids
    assert not set(train["match_id"]) & set(val["match_id"])
    assert not pd.concat([train, val]).duplicated(["match_id", "possession"]).any()


@pytest.fixture(scope="module")
def tv():
    df = synthetic_possessions(n_matches=20, per_match=60, seed=3)
    tr_ids = sorted(df["match_id"].unique())[:14]
    return df[df["match_id"].isin(tr_ids)].reset_index(drop=True), df[~df["match_id"].isin(tr_ids)].reset_index(drop=True)


@pytest.mark.parametrize("method", ["kmeans", "gmm"])
def test_preprocessing_fitted_on_training_only(tv, method):
    train, val = tv
    model = P.make_model(method, A, 2, seed=0).fit(train[A])
    scaler = model.named_steps["prep"].named_steps["scale"]
    assert scaler.n_samples_seen_ == len(train)
    logged = train[A].astype(float).copy()
    for c in ("n_passes", "tempo", "mean_pass_length"):
        logged[c] = np.log1p(logged[c])
    assert np.allclose(scaler.mean_, logged.mean().to_numpy())


def test_outcome_features_are_refused_by_the_protocol(tv):
    train, val = tv
    with pytest.raises(ValueError, match="outcome information"):
        P.evaluate_candidate(train, val, "kmeans", [*A, "has_shot"], 2, n_seeds=2, n_boot=2, sample_size=200)


@pytest.mark.parametrize("method", ["kmeans", "gmm"])
def test_evaluate_candidate_is_deterministic_and_finds_known_structure(tv, method):
    train, val = tv
    a = P.evaluate_candidate(train, val, method, A, 2, n_seeds=3, n_boot=3, sample_size=400)
    b = P.evaluate_candidate(train, val, method, A, 2, n_seeds=3, n_boot=3, sample_size=400)
    assert a == b
    assert a["seed_ari_min"] == 1.0 and a["bootstrap_ari_min"] == 1.0 and a["replication_ari"] == 1.0
    assert a["silhouette_gap"] > 0.2 and P.passes_gates(a)
    assert ("val_loglik_per_possession" in a) == (method == "gmm")
    with pytest.raises(ValueError, match="unknown method"):
        P.make_model("dbscan", A, 2, 0)


def test_selection_rule():
    rows = pd.DataFrame([
        {"method": "kmeans", "k": 3, "seed_ari_min": 0.9, "bootstrap_ari_min": 0.9, "min_cluster_share": 0.1, "silhouette_gap": 0.05},
        {"method": "kmeans", "k": 4, "seed_ari_min": 0.5, "bootstrap_ari_min": 0.9, "min_cluster_share": 0.1, "silhouette_gap": 0.30},
        {"method": "gmm", "k": 2, "seed_ari_min": 0.9, "bootstrap_ari_min": 0.9, "min_cluster_share": 0.1, "silhouette_gap": 0.05},
        {"method": "kmeans", "k": 5, "seed_ari_min": 0.9, "bootstrap_ari_min": 0.9, "min_cluster_share": 0.02, "silhouette_gap": 0.20},
    ])
    best = P.select_model(rows)
    assert (best["method"], best["k"], best["passed_gates"]) == ("gmm", 2, True)   # tie on gap -> smaller k
    none_pass = rows.assign(seed_ari_min=0.1)
    best = P.select_model(none_pass)
    assert best["passed_gates"] is False and best["k"] == 4                     # best gap, flagged as failing
    with pytest.raises(ValueError, match="no candidates"):
        P.select_model(rows.iloc[0:0])


def test_test_set_lock(tmp_path, league):
    a = P.three_way_match_split(league)
    path = tmp_path / "frozen_model.json"
    with pytest.raises(RuntimeError, match="no frozen configuration"):
        P.check_frozen(path, a)
    cfg = {"method": "kmeans", "k": 3, "seed": 2026, "feature_set": "X"}
    frozen = P.freeze(path, cfg, a)
    assert P.check_frozen(path, a)["config"] == cfg
    other = P.three_way_match_split(league, seed=9)
    with pytest.raises(RuntimeError, match="split differs"):
        P.check_frozen(path, other)
    record = json.loads(path.read_text())
    record["config"]["k"] = 4
    path.write_text(json.dumps(record))
    with pytest.raises(RuntimeError, match="edited after freezing"):
        P.check_frozen(path, a)
    P.freeze(path, cfg, a)
    P.record_test(path.with_name("final_test_results.json"), frozen, {"silhouette": 0.1})
    P.freeze(path, cfg, a)                                                      # same config: allowed
    with pytest.raises(RuntimeError, match="after seeing test results"):
        P.freeze(path, {**cfg, "k": 4}, a)
