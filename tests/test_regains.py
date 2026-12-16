"""Day 6: regain classification edge cases (synthetic event sequences)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from footnol.analytics import regains as rg

BASE = {"match_id": 1, "period": 1, "outcome": None, "detail_type": None, "pass_type": None,
        "ball_recovery_offensive": False, "ball_recovery_failure": False, "play_pattern": "Regular Play"}


def seq(*events):
    """events: (index, possession, possession_team, team, event_type, x, y, extra dict)."""
    rows = []
    for i, pos, pteam, team, et, x, y, *extra in events:
        rows.append({**BASE, "event_id": f"e{i}", "index": i, "possession": pos, "possession_team": pteam,
                     "team": team, "event_type": et, "location_x": x, "location_y": y, **(extra[0] if extra else {})})
    return pd.DataFrame(rows)


def poss(*rows):
    """rows: (possession, team, start_index, origin)."""
    return pd.DataFrame([{"match_id": 1, "possession": p, "team": t, "start_index": s, "origin": o}
                         for p, t, s, o in rows])


def label(ev, ps, possession=2, column="regain_type"):
    out = rg.classify_match(ev, ps).set_index("possession")
    return out.loc[possession, column], out.loc[possession]


def opp_then(*own_events, opp_extra=None):
    """Opponent A has possession 1 (two passes), then team B's events."""
    return seq((1, 1, "A", "A", "Pass", 30.0, 40.0), (2, 1, "A", "A", "Pass", 50.0, 30.0, opp_extra or {}),
               *own_events)


def test_successful_interception():
    ev = opp_then((3, 1, "A", "B", "Interception", 60.0, 50.0, {"outcome": "Won"}),
                  (4, 2, "B", "B", "Pass", 61.0, 50.0))
    lab, row = label(ev, poss((1, "A", 1, "open_play"), (2, "B", 4, "open_play")))
    assert lab == "interception" and row["evidence_event_id"] == "e3"
    assert (row["regain_x"], row["regain_y"]) == (60.0, 50.0) and not row["evidence_by_opponent"]


def test_failed_interception_is_not_a_regain_but_counts_in_the_broad_definition():
    ev = opp_then((3, 1, "A", "B", "Interception", 60.0, 50.0, {"outcome": "Lost In Play"}),
                  (4, 2, "B", "B", "Carry", 62.0, 50.0))
    ps = poss((1, "A", 1, "open_play"), (2, "B", 4, "open_play"))
    assert label(ev, ps)[0] == "unknown"
    assert label(ev, ps, column="regain_type_broad")[0] == "interception"


def test_interception_pass_type():
    ev = opp_then((3, 2, "B", "B", "Pass", 55.0, 20.0, {"pass_type": "Interception"}))
    assert label(ev, poss((1, "A", 1, "open_play"), (2, "B", 3, "open_play")))[0] == "interception"


def test_defensive_and_offensive_ball_recovery():
    ev = opp_then((3, 2, "B", "B", "Ball Recovery", 30.0, 40.0))
    ps = poss((1, "A", 1, "open_play"), (2, "B", 3, "open_play"))
    assert label(ev, ps)[0] == "ball_recovery"
    off = opp_then((3, 2, "B", "B", "Ball Recovery", 100.0, 40.0, {"ball_recovery_offensive": True}))
    assert label(off, ps)[0] == "loose_ball_other"
    fail = opp_then((3, 1, "A", "B", "Ball Recovery", 30.0, 40.0, {"ball_recovery_failure": True}),
                    (4, 2, "B", "B", "Pass", 31.0, 40.0))
    assert label(fail, poss((1, "A", 1, "open_play"), (2, "B", 4, "open_play")))[0] == "unknown"


def test_recovery_pass_type():
    ev = opp_then((3, 2, "B", "B", "Pass", 30.0, 40.0, {"pass_type": "Recovery"}))
    assert label(ev, poss((1, "A", 1, "open_play"), (2, "B", 3, "open_play")))[0] == "ball_recovery"


def test_duel_without_confirmed_possession_is_not_a_tackle():
    lost = opp_then((3, 1, "A", "B", "Duel", 40.0, 40.0, {"detail_type": "Tackle", "outcome": "Lost In Play"}),
                    (4, 2, "B", "B", "Carry", 41.0, 40.0))
    ps = poss((1, "A", 1, "open_play"), (2, "B", 4, "open_play"))
    assert label(lost, ps)[0] == "unknown"
    aerial = opp_then((3, 1, "A", "B", "Duel", 40.0, 40.0, {"detail_type": "Aerial Lost"}),
                      (4, 2, "B", "B", "Carry", 41.0, 40.0))
    assert label(aerial, ps)[0] == "unknown"
    won = opp_then((3, 1, "A", "B", "Duel", 40.0, 40.0, {"detail_type": "Tackle", "outcome": "Won"}),
                   (4, 2, "B", "B", "Carry", 41.0, 40.0))
    assert label(won, ps)[0] == "tackle_duel"


def test_tackle_has_priority_over_the_opponents_dispossession():
    ev = opp_then((3, 1, "A", "A", "Dispossessed", 80.0, 40.0),
                  (4, 1, "A", "B", "Duel", 40.0, 40.0, {"detail_type": "Tackle", "outcome": "Won"}),
                  (5, 2, "B", "B", "Carry", 40.0, 40.0))
    assert label(ev, poss((1, "A", 1, "open_play"), (2, "B", 5, "open_play")))[0] == "tackle_duel"


def test_opponent_error_location_is_the_regaining_touch():
    ev = opp_then((3, 1, "A", "A", "Miscontrol", 90.0, 10.0), (4, 2, "B", "B", "Carry", 31.0, 70.0))
    lab, row = label(ev, poss((1, "A", 1, "open_play"), (2, "B", 4, "open_play")))
    assert lab == "opponent_error" and row["evidence_by_opponent"] and row["evidence_event_id"] == "e3"
    assert (row["regain_x"], row["regain_y"]) == (31.0, 70.0)
    assert row["regain_location_source"] == "own_touch_after_error"
    assert (row["prev_end_x"], row["prev_end_y"]) == (30.0, 70.0)               # mirrored: 120 - 90, 80 - 10


def test_window_never_reaches_an_earlier_possession():
    # A is dispossessed (possession 1), B wins the duel out of play, A restarts with a goal kick
    # (possession 2) that goes astray, B recovers it (possession 3): a recovery, not A's earlier error.
    ev = seq((1, 1, "A", "A", "Dispossessed", 2.0, 23.0), (2, 1, "A", "B", "Duel", 118.0, 57.0,
                                                           {"detail_type": "Tackle", "outcome": "Lost Out"}),
             (3, 2, "A", "A", "Pass", 7.0, 36.0, {"pass_type": "Goal Kick", "outcome": "Incomplete"}),
             (4, 3, "B", "B", "Pass", 52.5, 63.0, {"pass_type": "Recovery"}))
    ps = poss((1, "A", 1, "open_play"), (2, "A", 3, "goal_kick"), (3, "B", 4, "open_play"))
    lab, row = label(ev, ps, possession=3)
    assert lab == "ball_recovery" and row["prev_possession"] == 2 and row["regain_x"] == 52.5


def test_goalkeeper_hold_vs_punch():
    ev = opp_then((3, 1, "A", "B", "Goal Keeper", 5.0, 40.0, {"detail_type": "Collected", "outcome": "Success"}),
                  (4, 2, "B", "B", "Pass", 6.0, 40.0))
    ps = poss((1, "A", 1, "open_play"), (2, "B", 4, "open_play"))
    assert label(ev, ps)[0] == "goalkeeper"
    punch = opp_then((3, 1, "A", "B", "Goal Keeper", 5.0, 40.0, {"detail_type": "Punch"}),
                     (4, 2, "B", "B", "Pass", 30.0, 40.0))
    assert label(punch, ps)[0] == "unknown"


def test_restart_is_never_a_turnover_and_same_team_is_not_a_regain():
    """B's throw-in after B's own possession, and B's open-play possession after B's own possession."""
    ev = seq((1, 1, "B", "B", "Pass", 30.0, 40.0), (2, 2, "B", "B", "Pass", 0.5, 79.0, {"pass_type": "Throw-in"}),
             (3, 3, "B", "B", "Carry", 40.0, 40.0))
    ps = poss((1, "B", 1, "open_play"), (2, "B", 2, "throw_in"), (3, "B", 3, "open_play"))
    out = rg.classify_match(ev, ps).set_index("possession")
    assert out.loc[2, "regain_type"] == "restart"
    assert out.loc[3, "regain_type"] == "same_team" and not out.loc[3, "prev_is_opponent"]
    assert out.loc[1, "regain_type"] == "unknown" and pd.isna(out.loc[1, "prev_possession"])   # nothing before


def test_unknown_when_no_evidence():
    ev = opp_then((3, 2, "B", "B", "Carry", 50.0, 40.0))
    lab, row = label(ev, poss((1, "A", 1, "open_play"), (2, "B", 3, "open_play")))
    assert lab == "unknown" and pd.isna(row["evidence_event_id"])
    assert row["regain_location_source"] == "first_event" and row["regain_x"] == 50.0


def test_missing_location_stays_missing():
    ev = opp_then((3, 2, "B", "B", "Ball Recovery", np.nan, np.nan), (4, 2, "B", "B", "Pass", np.nan, np.nan))
    lab, row = label(ev, poss((1, "A", 1, "open_play"), (2, "B", 3, "open_play")))
    assert lab == "ball_recovery"
    assert row["regain_location_source"] == "missing" and pd.isna(row["regain_x"]) and pd.isna(row["first_event_x"])


def test_window_does_not_cross_a_period_boundary():
    ev = opp_then((3, 1, "A", "B", "Interception", 60.0, 50.0, {"outcome": "Won"}),
                  (4, 2, "B", "B", "Carry", 40.0, 40.0, {"period": 2}))
    out = rg.classify_match(ev, poss((1, "A", 1, "open_play"), (2, "B", 4, "open_play"))).set_index("possession")
    assert out.loc[2, "regain_type"] == "unknown"             # no earlier possession in period 2
    assert pd.isna(out.loc[2, "prev_possession"])


def test_order_is_event_index_not_timestamp_or_row_order():
    ev = opp_then((3, 1, "A", "B", "Interception", 60.0, 50.0, {"outcome": "Won"}),
                  (4, 2, "B", "B", "Pass", 61.0, 50.0))
    shuffled = ev.sample(frac=1.0, random_state=1)
    ps = poss((1, "A", 1, "open_play"), (2, "B", 4, "open_play"))
    assert label(shuffled, ps)[0] == "interception"
    late = ev.assign(index=ev["index"].replace({3: 5}))            # the interception now comes after e1
    assert label(late, ps)[0] == "unknown"


def test_window_size_limits_evidence():
    ev = opp_then((3, 1, "A", "B", "Interception", 60.0, 50.0, {"outcome": "Won"}),
                  *[(4 + i, 1, "A", "A", "Pass", 50.0, 40.0) for i in range(6)], (10, 2, "B", "B", "Carry", 40.0, 40.0))
    ps = poss((1, "A", 1, "open_play"), (2, "B", 10, "open_play"))
    assert label(ev, ps)[0] == "unknown"
    assert rg.classify_match(ev, ps, window=7).set_index("possession").loc[2, "regain_type"] == "interception"


def test_input_checks():
    ev = opp_then((3, 2, "B", "B", "Carry", 50.0, 40.0))
    with pytest.raises(KeyError, match="pipeline >= 2.9"):
        rg.classify_match(ev.drop(columns="detail_type"), poss((2, "B", 3, "open_play")))
    with pytest.raises(ValueError, match="one match"):
        rg.classify_match(pd.concat([ev, ev.assign(match_id=2)]), poss((2, "B", 3, "open_play")))
    with pytest.raises(ValueError, match="not among on-ball events"):
        rg.classify_match(ev, poss((2, "B", 99, "open_play")))


def test_from_keeper_play_pattern_alone_is_not_a_goalkeeper_regain():
    """Real case (3754183/172): the opponent keeper's long pass is intercepted; StatsBomb labels the
    interceptor's possession From Keeper. It must be an interception."""
    ev = seq((1, 1, "A", "A", "Pass", 13.0, 28.0, {"play_pattern": "From Keeper", "pass_outcome": "Incomplete"}),
             (2, 2, "B", "B", "Pass", 54.0, 29.0, {"play_pattern": "From Keeper", "pass_type": "Interception"}))
    assert label(ev, poss((1, "A", 1, "open_play"), (2, "B", 2, "open_play")))[0] == "interception"
