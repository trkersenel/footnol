"""Day 7: nested geometry models, validation-only selection, matched comparison, bootstrap (synthetic)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from footnol.analytics import geometry_analysis as ga
from footnol.analytics import team_effects as te

TEAMS = ["A", "B", "C", "D"]


def league(type_effect: float = 0.0, n_poss: int = 50, seed: int = 0, legs: int = 3) -> pd.DataFrame:
    """Directness falls with start_x (pure geometry); interceptions start higher up the pitch.
    ``type_effect`` adds a true interception effect at equal location."""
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
                        t = rng.choice(["ball_recovery", "interception"])
                        x = rng.uniform(5, 70) if t == "ball_recovery" else rng.uniform(40, 115)
                        y = rng.uniform(0, 80)
                        d = 0.6 - 0.005 * x + (type_effect if t == "interception" else 0) + rng.normal(scale=0.1)
                        rows.append({"match_id": mid, "team": team, "opponent": opp, "is_home": home,
                                     "game_state": rng.choice(["level", "leading"]), "minute_window": "P1 0-15",
                                     "numbers": "even", "regain_type": t, "start_x": x, "start_y": y,
                                     "regain_third": "defensive" if x < 40 else ("middle" if x < 80 else "attacking"),
                                     "path_directness": d})
    return pd.DataFrame(rows)


def split(df):
    held = df["match_id"] % 4 == 0
    return df[~held].reset_index(drop=True), df[held].reset_index(drop=True)


def test_geometry_absorbs_a_purely_geometric_type_difference():
    tr, ho = split(league(type_effect=0.0))
    models, pairs = ga.evaluate(tr, ho, "path_directness", ga.nested_specs("G"), ga.PAIRS, TEAMS, n_boot=200)
    gain = pairs.set_index(["model", "reference"])
    assert gain.loc[("B", "intercept"), "lo"] > 0.2                   # geometry explains a lot
    d = gain.loc[("D", "B")]                                          # type after geometry: nothing
    assert abs(d["r2_gain_held"]) < 0.01 and d["lo"] < 0 < d["hi"] + 1e-9
    a3 = gain.loc[("A+T3", "A")]                                      # but the Day 6 style model "finds" location
    assert a3["lo"] > 0.1
    assert models.loc["E", "columns"] == models.loc["A+G", "columns"] + 1


def test_type_effect_at_equal_location_is_recovered():
    tr, _ = split(league(type_effect=0.05, seed=2))
    point, draws, deficient, _ = ga.fit_bootstrap(tr, "path_directness", ga.nested_specs()["D"], TEAMS, n_boot=200)
    t = ga.coefficient_table(point, draws, ["regain_type["]).loc["regain_type[interception]"]
    assert t["estimate"] == pytest.approx(0.05, abs=0.015) and t["lo"] > 0 and deficient == 0


def test_split_integrity_and_unseen_levels():
    tr, ho = split(league())
    with pytest.raises(ValueError, match="both the fitting and the scoring"):
        ga.evaluate(tr, pd.concat([ho, tr.head(5)]), "path_directness", {"B": ga.Spec(geometry="G")}, (), TEAMS)
    bad = ho.assign(regain_type="tackle_duel")
    with pytest.raises(ValueError, match="not seen in training"):
        ga.evaluate(tr, bad, "path_directness", {"D": ga.nested_specs()["D"]}, (), TEAMS)
    with pytest.raises(ValueError, match="absent from training"):
        ga.Design(ga.nested_specs()["D"], TEAMS).fit(tr[tr["regain_type"] != "ball_recovery"])
    with pytest.raises(ValueError, match="missing"):
        ga.evaluate(tr.assign(path_directness=np.nan), ho, "path_directness", {"B": ga.Spec(geometry="G")}, (), TEAMS)


def test_preprocessing_uses_training_rows_only():
    tr, ho = split(league())
    a = ga.Design(ga.nested_specs()["E"], TEAMS).fit(tr)
    b = ga.Design(ga.nested_specs()["E"], TEAMS).fit(tr)
    b.transform(ho.assign(start_x=ho["start_x"] * 0 + 119))          # transforming held data learns nothing
    assert np.allclose(a.geometry_.blocks[0].knots_, b.geometry_.blocks[0].knots_)
    assert np.allclose(a.transform(tr)[0], b.transform(tr)[0])


def test_validation_only_selection_rule():
    models = pd.DataFrame({"mse_held": [0.100, 0.099, 0.0995]}, index=["G", "G_int", "G_int2"])
    pairs = pd.DataFrame([{"model": "G_int", "reference": "G", "lo": 0.001},
                          {"model": "G_int2", "reference": "G", "lo": -0.001}])
    assert ga.adopt_interaction(models, pairs, "G", "G_int")
    assert not ga.adopt_interaction(models, pairs, "G", "G_int2")
    with pytest.raises(KeyError):
        ga.adopt_interaction(models, pairs, "G", "G_other")


def test_matched_difference_removes_location_confounding_and_counts_exclusions():
    df = league(type_effect=0.0, seed=3)
    df["cell"] = (np.floor(df["start_x"] / 5) * 5).astype(str)
    m = ga.matched_difference(df, "regain_type", "interception", "ball_recovery", "cell", "path_directness",
                              min_n=20, n_boot=200)
    assert m["raw_difference"] < -0.15                                # interceptions start higher up
    assert abs(m["matched_difference"]) < 0.02 and m["lo"] < 0 < m["hi"]
    assert m["level_retained"] < m["level_possessions"]               # interceptions beyond x = 70 have no partner
    assert m["lo_bonferroni"] <= m["lo"] and m["hi_bonferroni"] >= m["hi"]
    strict = ga.matched_difference(df, "regain_type", "interception", "ball_recovery", "cell", "path_directness",
                                   min_n=10_000, n_boot=10)
    assert strict["cells_eligible"] == 0 and np.isnan(strict["matched_difference"])


def test_bootstrap_reproducible_and_identical_to_day5_bootstrap():
    df = league(seed=4)
    a = ga.fit_bootstrap(df, "path_directness", ga.nested_specs()["A"], TEAMS, n_boot=30, seed=7)
    b = ga.fit_bootstrap(df, "path_directness", ga.nested_specs()["A"], TEAMS, n_boot=30, seed=7)
    assert a[1].equals(b[1])
    day5, deficient = te.bootstrap_fit(df, "path_directness", TEAMS, n_boot=30, seed=7)
    assert deficient == a[2] == 0
    point5 = te.fit(df, "path_directness", TEAMS)[0]
    assert np.allclose(a[0][[f"effect[{t}]" for t in TEAMS]].to_numpy(), point5.to_numpy())
    cols = [f"effect[{t}]" for t in TEAMS]
    assert np.allclose(a[1][cols].to_numpy(), day5[cols].to_numpy(), atol=1e-10)


def test_team_table_ranks_and_sizes():
    df = league(seed=5)
    point, draws, _, _ = ga.fit_bootstrap(df, "path_directness", ga.nested_specs()["A+G"], TEAMS, n_boot=100)
    t = ga.team_table(point, draws, TEAMS, df)
    assert sorted(t["rank"]) == [1, 2, 3, 4] and (t["rank_lo"] <= t["rank_hi"]).all()
    assert (t["lo_bonferroni"] <= t["lo"]).all() and abs(t["estimate"].sum()) < 1e-10
    assert t["possessions"].sum() == len(df) and (t["matches"] == 18).all()


def test_binned_profile_flags_small_bins():
    df = league(seed=6)
    p = ga.binned_profile(df, "start_x", "path_directness", width=10, min_n=100, n_boot=50)
    assert p["possessions"].sum() == len(df)
    assert p.loc[p["small"], "lo"].isna().all() and p.loc[~p["small"], "lo"].notna().all()
