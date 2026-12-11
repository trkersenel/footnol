"""Possession extraction on the hand-checkable synthetic match (tests/conftest.py).

Possessions in the fixture: 1 Home (e4 complete, e5 incomplete), 2 Away (e6),
3 Home (e7 assist -> e8 goal, e9 -> e10 saved shot), 4 Away in period 2 (opponent
own goal + shot off target). Period 5 (shootout) must be ignored.
"""

from __future__ import annotations

import pandas as pd
import pytest

from footnol.analytics.possessions import POSSESSION_COLUMNS, extract_possessions, possession_report, zone
from footnol.data.loader import normalize_events


@pytest.fixture
def events(raw_events) -> pd.DataFrame:
    return normalize_events(raw_events, match_id=1)


@pytest.fixture
def poss(events) -> pd.DataFrame:
    return extract_possessions(events).set_index("possession")


@pytest.mark.parametrize(("xy", "expected"), [
    ((10, 10), "defensive_third_left"), ((60, 40), "middle_third_centre"),
    ((100, 70), "final_third_right"), ((80, 80 / 3), "final_third_centre"), ((float("nan"), 3), None)])
def test_zone(xy, expected):
    assert zone(*xy) == expected


def test_schema_and_rows(events):
    p = extract_possessions(events)
    assert list(p.columns) == POSSESSION_COLUMNS
    assert p["possession"].tolist() == [1, 2, 3, 4]          # period-5 shootout excluded
    assert p["team"].tolist() == ["Home FC", "Away FC", "Home FC", "Away FC"]


def test_spatial_and_sequence_features(poss):
    p1 = poss.loc[1]
    assert (p1.start_x, p1.start_y) == (60.0, 40.0)
    assert (p1.end_x, p1.end_y) == (80.0, 30.0)             # last action = incomplete pass: its origin
    assert p1.n_passes == 2 and p1.n_completed_passes == 1
    assert p1.n_forward_passes == 2 and p1.n_completed_forward_passes == 1
    assert p1.net_progression_x == pytest.approx(20.0)
    p3 = poss.loc[3]
    assert p3.start_zone == "final_third_centre"
    assert p3.max_x == 110.0                                 # pass end location counts
    assert p3.width_y == pytest.approx(10.0)                 # y from 30 to 40
    assert p3.n_players == 2 and p3.n_shots == 2
    assert p3.xg == pytest.approx(0.5)
    assert p3.duration_s == pytest.approx(62.0)              # 120 s -> 182 s


def test_outcomes_and_end_reasons(poss):
    assert poss.loc[1, "end_reason"] == "turnover"           # next possession: Away, regular play
    assert poss.loc[3, "outcome"] == "goal" and poss.loc[3, "end_reason"] == "goal"
    assert bool(poss.loc[4, "has_goal"]) is True             # opponent own goal credited via Own Goal For
    assert poss.loc[4, "period"] == 2
    assert poss.loc[2, "next_possession_team"] == "Home FC"


def test_admin_only_possession_is_excluded(events):
    no_play = events[~events["event_id"].isin(["e4", "e5"])]  # possession 1 keeps only Starting XI/Half Start
    p = extract_possessions(no_play)
    assert 1 not in set(p["possession"])
    assert possession_report(no_play, p)["excluded_without_on_ball_action"] == [1]


def test_half_time_admin_events_do_not_stretch_a_possession(events):
    ev = events.copy()
    ev.loc[ev["event_id"] == "e12", "possession"] = 3         # P2 Half Start inherits P1's last id
    p = extract_possessions(ev).set_index("possession")
    assert p.loc[3, "period"] == 1
    assert p.loc[3, "duration_s"] == pytest.approx(62.0)
    assert possession_report(ev, p.reset_index())["ids_spanning_periods"] == 1


def test_report_reconciles_passes(events):
    p = extract_possessions(events)
    rep = possession_report(events, p)
    assert rep["passes_outside_own_possessions"] == {"Away FC": 0, "Home FC": 0}
    assert rep["extracted"] == 4
