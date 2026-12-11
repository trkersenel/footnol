"""Tests for the Metrica tracking parser on a tiny synthetic file in the real format."""

from __future__ import annotations

import numpy as np
import pytest

from footnol.data import metrica as M

# Same layout as Sample_Game_1_RawTrackingData_Home_Team.csv: 3 header rows,
# (x, y) column pairs per player, ball last. Player 2 is a substitute (NaN in P1).
CSV = """,,,Home,,Home,,Home,,,
,,,11,,1,,2,,,
Period,Frame,Time [s],Player11,,Player1,,Player2,,Ball,
1,1,0.04,0.05,0.50,0.40,0.20,NaN,NaN,0.50,0.50
1,2,0.08,0.05,0.50,0.42,0.22,NaN,NaN,0.52,0.51
2,3,0.12,0.95,0.50,0.60,0.80,0.70,0.30,NaN,NaN
"""


@pytest.fixture
def tracking(tmp_path):
    path = tmp_path / "home.csv"
    path.write_text(CSV, encoding="utf-8")
    return M.read_tracking(path)


def test_read_tracking_columns_and_nan_substitutes(tracking):
    assert list(tracking.columns) == ["period", "time_s", "Home_11_x", "Home_11_y", "Home_1_x", "Home_1_y",
                                      "Home_2_x", "Home_2_y", "ball_x", "ball_y"]
    assert tracking.index.name == "frame"
    assert tracking["Home_2_x"].isna().sum() == 2          # sub not on the pitch in period 1
    assert M.player_columns(tracking) == ["Home_11", "Home_1", "Home_2"]


def test_direction_inference_and_normalisation(tracking):
    assert M.attacks_left_to_right(tracking, 1) is True     # mean x of starters < 0.5
    assert M.attacks_left_to_right(tracking, 2) is False    # teams switch ends
    norm = M.normalise_direction(tracking)
    assert norm.loc[1, "Home_1_x"] == pytest.approx(0.40)   # period 1 untouched
    assert norm.loc[3, "Home_1_x"] == pytest.approx(0.40)   # period 2 rotated: 1 - 0.60
    assert norm.loc[3, "Home_1_y"] == pytest.approx(0.20)   # 1 - 0.80
    assert np.isnan(norm.loc[3, "ball_x"])                  # NaN stays NaN


def test_to_metres():
    x, y = M.to_metres([0.0, 0.5, 1.0], [0.0, 0.5, 1.0])
    assert x.tolist() == [0.0, 52.5, 105.0] and y.tolist() == [0.0, 34.0, 68.0]


def test_team_shape_and_goalkeeper(tracking):
    assert M.goalkeeper(tracking) == "Home_11"
    shape = M.team_shape(tracking, exclude=("Home_11",))
    assert shape.loc[3, "length_m"] == pytest.approx((0.70 - 0.60) * 105)
    assert shape.loc[3, "width_m"] == pytest.approx((0.80 - 0.30) * 68)
    assert shape.loc[1, "players_tracked"] == 1


def test_fetch_rejects_epts_game():
    with pytest.raises(ValueError, match="EPTS"):
        M.fetch_sample_game(3)
