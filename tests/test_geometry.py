"""Day 7: coordinates, directional outcomes, spline / bin features, frozen-artifact guard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from footnol.analytics import geometry as geo


def poss(**over):
    base = {"start_x": 10.0, "start_y": 40.0, "end_x": 40.0, "end_y": 80.0, "path_length": 50.0,
            "forward_distance": 30.0, "backward_distance": 0.0, "path_net_progression": 30.0}
    return pd.DataFrame([{**base, **over}])


def test_orientation_and_normalization():
    x, y = geo.normalize_xy([10.0, 100.0, np.nan], [5.0, 70.0, 3.0], [True, False, True])
    assert x[0] == 110.0 and y[0] == 75.0                   # rotated 180 degrees
    assert x[1] == 100.0 and y[1] == 70.0                   # own team unchanged
    assert np.isnan(x[2]) and y[2] == 77.0                  # missing stays missing
    x2, y2 = geo.normalize_xy(*geo.normalize_xy(30.0, 20.0, True), True)
    assert (float(x2), float(y2)) == (30.0, 20.0)           # involution


def test_pitch_check_counts_missing_and_outside_without_fixing():
    df = pd.DataFrame({"start_x": [1.0, np.nan, 121.0], "start_y": [1.0, 2.0, 3.0],
                       "end_x": [5.0, 6.0, 7.0], "end_y": [-1.0, 2.0, 3.0]})
    c = geo.pitch_check(df)
    assert c["start_x"] == {"missing": 1, "outside": 1} and c["end_y"] == {"missing": 0, "outside": 1}
    assert np.isnan(df.loc[1, "start_x"]) and df.loc[2, "start_x"] == 121.0


def test_displacement_and_movement_shares():
    p = geo.add_geometry_outcomes(poss())
    assert p["straightness"].iloc[0] == pytest.approx(1.0)                 # hypot(30, 40) / 50
    assert p["forward_share"].iloc[0] == pytest.approx(0.6)
    assert p["backward_share"].iloc[0] == 0.0
    assert p["available_space_use"].iloc[0] == pytest.approx(30 / 110)
    q = geo.add_geometry_outcomes(poss(end_x=0.0, end_y=40.0, path_length=40.0, forward_distance=15.0,
                                       backward_distance=25.0, path_net_progression=-10.0))
    assert q["straightness"].iloc[0] == pytest.approx(10 / 40)
    assert q["backward_share"].iloc[0] == pytest.approx(25 / 40)
    # forward share - backward share is path directness by construction
    d = q["path_net_progression"] / q["path_length"]
    assert (q["forward_share"] - q["backward_share"]).iloc[0] == pytest.approx(d.iloc[0])


def test_zero_length_path_and_available_space_cap():
    p = geo.add_geometry_outcomes(poss(path_length=0.0, end_x=10.0, end_y=40.0, forward_distance=0.0,
                                       path_net_progression=0.0))
    assert p[["straightness", "forward_share", "backward_share"]].isna().all(axis=None)
    short = geo.add_geometry_outcomes(poss(path_length=0.5))
    assert bool(short["short_path"].iloc[0])
    late = geo.add_geometry_outcomes(poss(start_x=119.0, end_x=120.0, path_net_progression=1.0))
    assert late["available_space_use"].iloc[0] == pytest.approx(1 / 5)       # denominator floored at 5 yd


def test_missing_start_location_is_not_imputed():
    df = pd.DataFrame({"start_x": [10.0, np.nan, 50.0, 70.0, 90.0, 30.0], "start_y": [40.0] * 6})
    with pytest.raises(ValueError, match="missing"):
        geo.rcs(df["start_x"], [10, 40, 80])
    assert geo.channel([10.0, np.nan, 70.0]).tolist() == ["left", None, "right"]
    assert np.isnan(geo.x_bin([np.nan], 5.0)[0])


def test_rcs_is_linear_beyond_the_outer_knots_and_keeps_x():
    knots = [10.0, 40.0, 70.0, 100.0]
    x = np.array([101.0, 105.0, 109.0, 113.0, 2.0, 5.0, 8.0])
    B = geo.rcs(x, knots)
    assert B.shape == (7, 3) and np.allclose(B[:, 0], x)
    for cols in (B[:4], B[4:]):                              # constant second differences = linear
        assert np.allclose(np.diff(cols, n=2, axis=0), 0, atol=1e-9)
    assert np.allclose(B[4:, 1:], 0)                        # below the first knot the non-linear terms vanish
    with pytest.raises(ValueError):
        geo.rcs(x, [10.0, 10.0, 20.0])


def test_bins_edges_and_sparse_pooling():
    assert geo.x_bin([0.0, 4.99, 5.0, 120.0], 5.0).tolist() == [0.0, 0.0, 5.0, 115.0]
    rng = np.random.default_rng(0)
    train = pd.DataFrame({"start_x": np.r_[rng.uniform(0, 10, 200), [117.0]], "start_y": 40.0})
    b = geo.Bins(5.0, with_channel=False, min_train=30).fit(train)
    assert b.pooled_ == 1 and "x115.0" not in b.levels_
    X, names = b.transform(pd.DataFrame({"start_x": [1.0, 7.0, 117.0, 60.0], "start_y": 40.0}))
    assert names[-1] == "cell[sparse]" and X[2, -1] == 1 and X[3, -1] == 1   # unseen cell pooled
    full = geo.Bins(5.0, with_channel=False, min_train=1).fit(train.iloc[:200])
    with pytest.raises(ValueError, match="absent from training"):
        full.transform(pd.DataFrame({"start_x": [60.0], "start_y": [40.0]}))


def test_geometry_features_learn_knots_from_training_only():
    rng = np.random.default_rng(1)
    train = pd.DataFrame({"start_x": rng.uniform(0, 60, 500), "start_y": rng.uniform(0, 80, 500)})
    held = pd.DataFrame({"start_x": rng.uniform(60, 120, 100), "start_y": rng.uniform(0, 80, 100)})
    g = geo.geometry("G").fit(train)
    sx = g.blocks[0]
    assert np.allclose(sx.knots_, np.quantile(train["start_x"], geo.KNOT_QUANTILES[5]))
    before = sx.knots_.copy()
    X, names = g.transform(held)
    assert np.array_equal(before, sx.knots_) and X.shape == (100, 4 + 3) and len(names) == 7
    assert geo.geometry("G_interaction").fit(train).transform(held)[0].shape[1] == 7 + 4
    with pytest.raises(RuntimeError):
        geo.geometry("G").transform(held)
    with pytest.raises(KeyError):
        geo.geometry("G_cubic_polynomial")


def test_frozen_artifact_guard(tmp_path):
    frozen = tmp_path / "directness"
    frozen.mkdir()
    (frozen / "frozen_model.json").write_text('{"a": 1}')
    before = geo.hash_tree([frozen])
    geo.assert_unchanged(before, geo.hash_tree([frozen]))
    (frozen / "frozen_model.json").write_text('{"a": 2}')
    with pytest.raises(RuntimeError, match="frozen artifacts changed"):
        geo.assert_unchanged(before, geo.hash_tree([frozen]))
    geo.assert_outside(tmp_path / "geometry", [frozen])
    with pytest.raises(ValueError, match="inside protected"):
        geo.assert_outside(frozen / "sub", [frozen])
