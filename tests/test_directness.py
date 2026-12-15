"""Day 5: directness definitions and the team-effect statistics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from footnol.analytics import directness as dr
from footnol.analytics import team_effects as te


def poss(**kw):
    base = {"path_net_progression": [30.0, -10.0, 0.0, 5.0], "path_length": [30.0, 20.0, 0.0, 10.0],
            "duration_s": [10.0, 0.5, 4.0, 5.0], "n_passes": [2, 1, 1, 4], "n_forward_passes": [2, 0, 1, 1],
            "forward_distance": [30.0, 5.0, 0.0, 7.5]}
    base.update(kw)
    return pd.DataFrame(base)


def test_directness_definitions_hand_checked():
    d = dr.add_directness(poss())
    assert d["path_directness"].tolist()[:2] == [1.0, -0.5] and np.isnan(d.loc[2, "path_directness"])
    assert d.loc[3, "path_directness"] == 0.5
    assert d["vertical_speed_raw"].tolist() == [3.0, -10.0, 0.0, 1.0]          # 0.5 s floored to 1 s
    assert d["forward_pass_ratio"].tolist() == [1.0, 0.0, 1.0, 0.25]
    assert d["progression_per_pass"].tolist() == [15.0, -10.0, 0.0, 1.25]
    with pytest.raises(KeyError, match="pipeline >= 2.8"):
        dr.add_directness(poss().drop(columns="path_length"))


def test_forward_distance_is_not_net_progression():
    """Back-and-forth: 40 yd forward, 30 back -> net 10, directness 10 / 70 (lateral 0)."""
    d = dr.add_directness(poss(path_net_progression=[10.0] * 4, path_length=[70.0] * 4,
                               forward_distance=[40.0] * 4))
    assert d.loc[0, "path_directness"] == pytest.approx(1 / 7) and d.loc[0, "tempo"] == 4.0


def test_winsor_limits_come_from_training_only():
    train = pd.DataFrame({"vertical_speed_raw": np.arange(101, dtype=float)})
    lo, hi = dr.winsor_limits(train)
    assert (lo, hi) == (1.0, 99.0)
    test = dr.apply_winsor(pd.DataFrame({"vertical_speed_raw": [-50.0, 50.0, 500.0]}), (lo, hi))
    assert test["vertical_speed"].tolist() == [1.0, 50.0, 99.0]


def test_scores_refuse_outcome_columns():
    with pytest.raises(ValueError, match="outcome information"):
        dr.check_score_inputs(["path_directness", "xg"])
    with pytest.raises(ValueError, match="outcome information"):
        dr.Composite(parts=("path_directness", "end_x", "forward_pass_ratio"))
    with pytest.raises(ValueError, match="sum to 1"):
        dr.Composite(weights=(0.5, 0.5, 0.5))


def test_composite_fitted_on_training():
    train = pd.DataFrame({"path_directness": [0.0, 1.0], "vertical_speed": [0.0, 10.0], "forward_pass_ratio": [0.0, 1.0]})
    c = dr.Composite().fit(train)
    assert c.transform(train).tolist() == pytest.approx([-1.0, 1.0])
    assert c.transform(pd.DataFrame({"path_directness": [0.5], "vertical_speed": [5.0],
                                     "forward_pass_ratio": [0.5]})).item() == pytest.approx(0.0)


def test_pca_sign_follows_the_primary_outcome():
    rng = np.random.default_rng(0)
    base = rng.normal(size=400)
    df = pd.DataFrame({c: base * (1 if c != "log_passes" else -1) + rng.normal(scale=0.3, size=400)
                       for c in dr.PCA_COLUMNS})
    load, ratio = dr.pca_loadings(df)
    assert load.loc["path_directness", "PC1"] > 0 and load.loc["log_passes", "PC1"] < 0 and ratio[0] > 0.7


# --- statistics -------------------------------------------------------------------------------------

TEAMS = ["A", "B", "C", "D"]
TRUE = {"A": 0.10, "B": 0.0, "C": -0.05, "D": -0.05}                        # sums to zero


def league(n_poss: int = 40, seed: int = 0, home_effect: float = 0.02) -> pd.DataFrame:
    """Double round robin of 4 teams; outcome = 0.3 + team effect + home effect + noise."""
    rng = np.random.default_rng(seed)
    rows, mid = [], 0
    for h in TEAMS:
        for a in TEAMS:
            if h == a:
                continue
            mid += 1
            for team, opp, home in ((h, a, True), (a, h, False)):
                for _ in range(n_poss):
                    rows.append({"match_id": mid, "team": team, "opponent": opp, "is_home": home,
                                 "game_state": rng.choice(["level", "leading", "trailing"]),
                                 "minute_window": rng.choice(["P1 0-15", "P2 75-90+"]), "numbers": "even",
                                 "y": 0.3 + TRUE[team] + home_effect * home + rng.normal(scale=0.02)})
    return pd.DataFrame(rows)


def test_effect_coding_sums_to_zero_and_recovers_effects():
    df = league()
    eff, coef = te.fit(df, "y", TEAMS)
    assert eff.sum() == pytest.approx(0.0, abs=1e-12)
    assert eff.to_numpy() == pytest.approx([TRUE[t] for t in TEAMS], abs=0.01)
    assert coef["is_home[True]"] == pytest.approx(0.02, abs=0.01)


def test_design_identifiability_and_missing_values():
    df = league()
    X, names = te.design(df, TEAMS)
    assert te.design_rank_ok(X) and len(names) == X.shape[1]
    one_match = df[df["match_id"] == 1]                                    # A v B only: C, D absent
    with pytest.raises(ValueError, match="rank deficient"):
        te.fit(one_match, "y", TEAMS)
    bad = df.copy()
    bad.loc[0, "game_state"] = None
    with pytest.raises(ValueError, match="not imputed"):
        te.fit(bad, "y", TEAMS)
    with pytest.raises(ValueError, match="unknown levels"):
        te.fit(df.assign(team=df["team"].replace("A", "Z")), "y", TEAMS)


def test_raw_vs_adjusted_when_context_confounds():
    """Team A plays most possessions while leading, and leading lowers y: raw A effect is biased
    down, the adjusted one is not."""
    df = league(seed=1)
    df["game_state"] = np.where(df["team"] == "A", "leading", "level")
    df.loc[(df["team"] == "B") & (df.index % 2 == 0), "game_state"] = "leading"
    df["y"] = df["y"] - 0.08 * (df["game_state"] == "leading")
    raw = te.raw_effects(df, "y", TEAMS)
    adj, _ = te.fit(df, "y", TEAMS)
    assert raw["A"] < TRUE["A"] - 0.03 and adj["A"] == pytest.approx(TRUE["A"], abs=0.015)


def test_match_bootstrap_is_deterministic_and_resamples_matches():
    df = league()
    stat = lambda d: pd.Series({"matches": d["match_id"].nunique(), "rows": len(d)})  # noqa: E731
    a = te.match_bootstrap(df, stat, n_boot=5, seed=1)
    b = te.match_bootstrap(df, stat, n_boot=5, seed=1)
    pd.testing.assert_frame_equal(a, b)
    assert (a["rows"] == 12 * 80).all() and (a["matches"] < 12).any()     # whole matches, with repeats
    ci = te.interval(pd.Series({"rows": 960.0}), a[["rows"]])
    assert ci.loc["rows", "lo"] == ci.loc["rows", "hi"] == 960


def test_icc_detects_between_team_variance():
    df = league()
    high = te.icc_team(df, "y")["icc"]
    flat = te.icc_team(df.assign(y=np.random.default_rng(2).normal(size=len(df))), "y")["icc"]
    assert high > 0.8 and abs(flat) < 0.2


def test_residualize_removes_context_not_team():
    df = league(home_effect=0.2)
    r = te.residualize_context(df, "y", TEAMS)
    home_gap = r[df["is_home"]].mean() - r[~df["is_home"]].mean()
    assert abs(home_gap) < 0.01
    assert r[df["team"] == "A"].mean() - r[df["team"] == "D"].mean() == pytest.approx(0.15, abs=0.02)


def test_replication_metric():
    a = pd.Series({"A": 1.0, "B": 2.0, "C": 3.0})
    assert te.replication(a, a * 2) == {"pearson": pytest.approx(1.0), "spearman": 1.0, "teams": 3}


def test_fast_bootstrap_matches_the_generic_one():
    df = league(n_poss=10)
    fast, deficient = te.bootstrap_fit(df, "y", TEAMS, n_boot=6, seed=4)
    slow = te.match_bootstrap(df, lambda d: te.fit(d, "y", TEAMS)[0], n_boot=6, seed=4)
    assert deficient == 0
    assert fast[[f"effect[{t}]" for t in TEAMS]].to_numpy() == pytest.approx(slow[TEAMS].to_numpy())


def test_ratio_of_match_sums_equals_possession_mean():
    """The context breakdown's bootstrap resamples matches and takes sum / count, which for the full
    sample is exactly the possession-level mean."""
    df = league(n_poss=7)
    g = df.groupby("match_id")["y"].agg(["sum", "count"])
    assert g["sum"].sum() / g["count"].sum() == pytest.approx(df["y"].mean())
