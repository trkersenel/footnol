"""Possession analysis (findings, derived columns, progression matrix) and its figures."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from footnol.analytics import possession_analysis as pa  # noqa: E402
from footnol.visualization import possessions as pv  # noqa: E402


@pytest.fixture
def poss() -> pd.DataFrame:
    rng = np.random.default_rng(0)  # deterministic synthetic league: 2 teams, 4 matches
    n = 400
    start_x = rng.uniform(0, 120, n)
    max_x = np.minimum(120, start_x + rng.uniform(0, 60, n))
    n_passes = rng.integers(0, 15, n)
    has_shot = (max_x > 100) & (rng.uniform(size=n) < 0.4)
    return pd.DataFrame({
        "match_id": rng.integers(1, 5, n), "team": np.where(np.arange(n) % 2 == 0, "A", "B"),
        "start_zone": [f"{pa.THIRD_ORDER[min(2, int(x // 40))]}_{'centre'}" for x in start_x],
        "start_x": start_x, "max_x": max_x, "n_passes": n_passes,
        "n_completed_passes": (n_passes * 0.8).astype(int), "n_forward_passes": (n_passes * 0.5).astype(int),
        "duration_s": rng.exponential(15, n), "n_players": rng.integers(1, 9, n), "n_carries": rng.integers(0, 8, n),
        "width_y": rng.uniform(0, 80, n), "net_progression_x": max_x - start_x - 5,
        "has_shot": has_shot, "has_goal": has_shot & (rng.uniform(size=n) < 0.15),
        "reached_attacking_third": max_x >= 80, "play_pattern": "Regular Play", "n_opponent_shots": 0,
    })


def test_add_derived(poss):
    d = pa.add_derived(poss)
    assert set(d["start_third"].dropna()) <= set(pa.THIRD_ORDER)
    assert (d.loc[d["max_x"] >= 80, "furthest_third"] == "attacking_third").all()
    assert (d.loc[d["max_x"] < 40, "furthest_third"] == "defensive_third").all()
    zero = d["n_passes"] == 0
    assert d.loc[zero, "forward_pass_ratio"].isna().all()                 # undefined, not 0
    assert d.loc[~zero, "forward_pass_ratio"].between(0, 1).all()


def test_progression_matrix_rows_sum_to_100(poss):
    m = pa.progression_matrix(poss)
    assert np.allclose(m[pa.THIRD_ORDER].sum(axis=1), 100)
    assert m.loc["attacking_third", "attacking_third"] == 100              # cannot regress below the start third
    assert int(m["n"].sum()) == len(poss)


def test_answer_questions_structure(poss):
    findings = pa.answer_questions(poss, "A")
    assert [f.question.split(".")[0] for f in findings] == [str(i) for i in range(1, 9)]
    for f in findings:
        assert f.definition and f.sample and f.result and f.limitations
    assert findings[0].values["mean"] == pytest.approx((poss["team"] == "A").sum() / poss.loc[poss["team"] == "A", "match_id"].nunique())
    table = findings[7].values["table"]
    assert {"with_shot", "without_shot", "with_shot_n"} <= set(table.columns)


def test_figures_render(poss, tmp_path, monkeypatch):
    logo = tmp_path / "logo.png"
    plt.imsave(logo, np.ones((10, 40, 3)))
    monkeypatch.setattr(pv, "statsbomb_logo_path", lambda: logo)        # no network in tests
    p = poss.assign(start_zone=poss["start_zone"])
    figs = [pv.plot_start_zones(p, "A", "s"), pv.plot_progression(p, "A", "s"),
            pv.plot_distribution(p, "A", "n_passes", np.arange(0, 16), "passes", "t", "n", discrete=True),
            pv.plot_attacking_sequences(p, "A", "s", ["n_passes", "duration_s"])]
    for fig in figs:
        assert isinstance(fig, plt.Figure)
        plt.close(fig)
