"""Day 6: descriptive summaries and baseline-vs-extended model comparison (synthetic league)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from footnol.analytics import regain_analysis as ra

TEAMS = ["A", "B", "C", "D"]
ZONE_EFFECT = {"defensive": 0.0, "middle": -0.05, "attacking": -0.15}


def league(zone_matters: bool, n_poss: int = 60, seed: int = 0, legs: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows, mid = [], 0
    for _ in range(legs):
        for h in TEAMS:
            for a in TEAMS:
                if h == a:
                    continue
                mid += 1
                for team, opp, home in ((h, a, True), (a, h, False)):
                    for _ in range(n_poss):
                        z = rng.choice(list(ZONE_EFFECT))
                        t = rng.choice(["ball_recovery", "interception", "tackle_duel"])
                        y = 0.35 + (ZONE_EFFECT[z] if zone_matters else 0) + rng.normal(scale=0.1)
                        rows.append({"match_id": mid, "team": team, "opponent": opp, "is_home": home,
                                     "game_state": "level", "minute_window": "P1 0-15", "numbers": "even",
                                     "regain_type": t, "regain_third": z, "path_directness": y,
                                     "path_net_progression": 40.0, "vertical_speed": 3.0, "forward_pass_ratio": 0.6,
                                     "duration_s": 10.0, "n_passes": 4, "reached_attacking_third": True,
                                     "entered_final_third": False, "has_shot": bool(rng.random() < 0.1)})
    return pd.DataFrame(rows)


EXT = {"regain_type": "ball_recovery", "regain_third": "defensive"}


def split(df):
    held = df["match_id"] % 4 == 0
    return df[~held].reset_index(drop=True), df[held].reset_index(drop=True)


def test_extended_model_gains_only_when_regain_context_matters():
    tr, ho = split(league(zone_matters=True))
    res = ra.compare_models(tr, ho, "path_directness", TEAMS, EXT, n_boot=100)
    assert res["r2_gain_held"] > 0.1 and res["r2_gain_held_lo"] > 0
    tr, ho = split(league(zone_matters=False))
    res = ra.compare_models(tr, ho, "path_directness", TEAMS, EXT, n_boot=100)
    assert abs(res["r2_gain_held"]) < 0.02 and res["r2_gain_held_lo"] < 0 < res["r2_gain_held_hi"] + 1e-9
    assert res["extended_columns"] == res["baseline_columns"] + 4


def test_level_missing_from_training_is_refused():
    tr, ho = split(league(zone_matters=True))
    tr = tr[tr["regain_type"] != "tackle_duel"]
    with pytest.raises(ValueError, match="rank deficient|absent from training"):
        ra.compare_models(tr, ho, "path_directness", TEAMS, EXT, n_boot=10)


def test_missing_values_are_not_imputed():
    tr, ho = split(league(zone_matters=True))
    tr.loc[0, "regain_third"] = None
    with pytest.raises(ValueError, match="not imputed"):
        ra.compare_models(tr, ho, "path_directness", TEAMS, EXT, n_boot=10)


def test_term_effects_recover_zone_effects():
    df = league(zone_matters=True, seed=2)
    t = ra.term_effects(df, "path_directness", TEAMS, EXT, n_boot=50).set_index(["term", "level"])
    assert t.loc[("regain_third", "attacking"), "estimate"] == pytest.approx(-0.15, abs=0.02)
    assert t.loc[("regain_third", "defensive"), "estimate"] == 0.0
    assert t.loc[("regain_type", "interception"), "lo"] < 0 < t.loc[("regain_type", "interception"), "hi"]
    assert t["possessions"].groupby(level=0).sum().eq(len(df)).all()


def test_group_summary_counts_and_small_groups():
    df = league(zone_matters=True, n_poss=10)
    s = ra.group_summary(df, "regain_third", n_boot=50).set_index("regain_third")
    assert s["possessions"].sum() == len(df) and s["share"].sum() == pytest.approx(1.0)
    assert (s["path_directness_lo"] <= s["path_directness"]).all() and (s["path_directness"] <= s["path_directness_hi"]).all()
    tiny = ra.group_summary(df.head(30), "regain_third", n_boot=10)
    assert tiny["small"].all() and tiny["path_directness_lo"].isna().all()
    with pytest.raises(ValueError, match="empty"):
        ra.group_summary(df.iloc[0:0], "regain_third")


def test_interaction_support_and_leave_one_team_out():
    df = league(zone_matters=True)
    assert ra.interaction_supported(df, min_cell=50) and not ra.interaction_supported(df, min_cell=10_000)
    loo = ra.leave_one_team_out(df, "path_directness", TEAMS, EXT, "regain_third")
    assert list(loo.index) == TEAMS and loo["regain_third[attacking]"].between(-0.2, -0.1).all()


def test_subset_effects_on_one_team():
    df = league(zone_matters=True, seed=4)
    a = df[df["team"] == "A"]
    t = ra.subset_effects(a, "path_directness", {"regain_third": "defensive", "regain_type": "ball_recovery"}, n_boot=50)
    assert t.loc["regain_third[attacking]", "estimate"] == pytest.approx(-0.15, abs=0.03)
    assert t.loc["regain_third[attacking]", "lo"] < t.loc["regain_third[attacking]", "estimate"] < t.loc["regain_third[attacking]", "hi"]
    with pytest.raises(ValueError, match="rank deficient"):
        ra.subset_effects(a[a["regain_third"] == "middle"].assign(x="k"), "path_directness", {"regain_third": "defensive",
                                                                                                "x": "z"}, n_boot=5)


def test_subset_effects_refuses_when_most_resamples_are_rank_deficient():
    df = league(zone_matters=True, seed=5)
    a = df[df["team"] == "A"].copy()
    one = a["match_id"] == a["match_id"].iloc[0]          # a level seen in one match only
    a["rare"] = np.where(one, "yes", "no")
    with pytest.raises(ValueError, match="full rank"):
        ra.subset_effects(a, "path_directness", {"regain_third": "defensive", "rare": "no"}, n_boot=200)
