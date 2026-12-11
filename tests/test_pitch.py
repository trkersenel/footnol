"""Coordinate normalisation, passing-network construction and plot smoke tests."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from footnol.data.loader import normalize_events  # noqa: E402
from footnol.visualization import pitch  # noqa: E402


# ---------------------------------------------------------- coordinate normalisation
@pytest.mark.parametrize(
    ("xy", "expected"),
    [((0, 0), (0.0, 0.0)), ((120, 80), (1.0, 1.0)), ((60, 40), (0.5, 0.5)), ((30, 60), (0.25, 0.75))],
)
def test_normalize_statsbomb(xy, expected):
    assert pitch.normalize_statsbomb(*xy) == pytest.approx(expected)


def test_statsbomb_to_metres_default_and_custom_pitch():
    assert pitch.statsbomb_to_metres(120, 80) == pytest.approx((105.0, 68.0))
    assert pitch.statsbomb_to_metres(60, 40, length=100, width=64) == pytest.approx((50.0, 32.0))


def test_mirror_is_a_180_degree_rotation_and_its_own_inverse():
    x, y = np.array([0.0, 30.0, 120.0]), np.array([0.0, 10.0, 80.0])
    mx, my = pitch.mirror_statsbomb(x, y)
    assert mx.tolist() == [120.0, 90.0, 0.0] and my.tolist() == [80.0, 70.0, 0.0]
    back = pitch.mirror_statsbomb(mx, my)
    assert np.allclose(back[0], x) and np.allclose(back[1], y)


def test_orientation_report_detects_left_to_right_attack():
    events = pd.DataFrame({
        "period": [1, 1, 1, 1], "team": ["A"] * 4,
        "event_type": ["Shot", "Pass", "Pass", "Pass"], "pass_type": [None, "Goal Kick", None, None],
        "position": [None, "Goalkeeper", "Left Back", "Right Back"],
        "location_x": [105.0, 6.0, 40.0, 40.0], "location_y": [40.0, 40.0, 8.0, 72.0],
    })
    report = pitch.orientation_report(events)
    assert bool(report.loc["A", "attacks_left_to_right"]) is True
    assert bool(report.loc["A", "y0_is_teams_left"]) is True


# ---------------------------------------------------------- passing network
def test_passing_network_window_nodes_and_edges(raw_events):
    events = normalize_events(raw_events, match_id=1)
    net = pitch.passing_network(events, "Home FC", min_passes=3)
    assert net.window_end.startswith("Substitution")
    assert net.n_passes == 3                                   # e4, e7, e9 (e5 incomplete)
    nodes = net.nodes.set_index("player")
    assert nodes.loc["Home Mid", "passes_made"] == 3
    assert nodes.loc["Home Striker", "passes_received"] == 3
    assert nodes.loc["Home Mid", "x"] == pytest.approx((60 + 90 + 95) / 3)
    assert nodes.loc["Home Striker", "x"] == pytest.approx((80 + 110 + 105) / 3)
    assert net.edges[["player_a", "player_b", "passes"]].values.tolist() == [[11, 12, 3]]
    assert pitch.passing_network(events, "Home FC", min_passes=4).edges.empty


# ---------------------------------------------------------- plots (smoke)
@pytest.mark.parametrize("plot", ["pass", "shot", "heatmap", "network"])
def test_plots_return_figures(raw_events, plot, tmp_path):
    events = normalize_events(raw_events, match_id=1)
    fig = {
        "pass": lambda: pitch.plot_pass_map(events, "Home FC"),
        "shot": lambda: pitch.plot_shot_map(events, "Home FC"),
        "heatmap": lambda: pitch.plot_event_heatmap(events, "Home Mid"),
        "network": lambda: pitch.plot_passing_network(events, "Home FC"),
    }[plot]()
    out = pitch.save_figure(fig, tmp_path / f"{plot}.png", dpi=40)
    assert out.exists() and out.stat().st_size > 0


def test_add_logo_places_image_axes(raw_events, tmp_path):
    import matplotlib.pyplot as plt

    logo = tmp_path / "logo.png"
    plt.imsave(logo, np.ones((20, 80, 3)))
    fig = pitch.plot_shot_map(normalize_events(raw_events, match_id=1), "Home FC")
    n_axes = len(fig.axes)
    pitch.add_logo(fig, logo)
    assert len(fig.axes) == n_axes + 1
    x0, y0, w, h = fig.axes[-1].get_position().bounds
    assert x0 + w <= 0.971 and y0 >= 0                  # inside the bottom-right corner
    plt.close(fig)
