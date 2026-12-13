"""Day 4: open-play vs restart classification."""

from __future__ import annotations

import pandas as pd
import pytest

from footnol.analytics import open_play as op
from footnol.analytics.possessions import extract_possessions
from footnol.data.loader import normalize_events


@pytest.fixture
def events(raw_events) -> pd.DataFrame:
    return normalize_events(raw_events, match_id=1)


def S(*values):
    return pd.Series(list(values), dtype=object)


def test_restart_action_uses_statsbomb_types_only():
    et = S("Pass", "Pass", "Pass", "Pass", "Pass", "Shot", "Shot", "Pass", "Pass", "Carry")
    pt = S("Corner", "Free Kick", "Throw-in", "Goal Kick", "Kick Off", None, None, "Recovery", None, "Corner")
    st = S(None, None, None, None, None, "Penalty", "Open Play", None, None, None)
    got = op.restart_action(et, pt, st).tolist()
    assert got == ["corner", "free_kick", "throw_in", "goal_kick", "kick_off", "penalty", None, None, None, None]


def test_direct_free_kick_and_corner_shots_are_restarts():
    got = op.restart_action(S("Shot", "Shot", "Shot"), S(None, None, None), S("Free Kick", "Corner", "Kick Off"))
    assert got.tolist() == ["free_kick", "corner", "kick_off"]


@pytest.mark.parametrize(("restart", "pattern", "first", "origin", "conflict"), [
    (None, "Regular Play", "Pass", "open_play", False),
    (None, "From Counter", "Ball Recovery", "open_play", False),
    (None, "From Keeper", "Goal Keeper", "open_play", False),            # keeper distribution is open play
    ("throw_in", "From Throw In", "Pass", "throw_in", False),
    ("free_kick", "From Free Kick", "Shot", "free_kick", False),        # direct free-kick shot
    ("penalty", "Other", "Shot", "penalty", False),                     # penalties carry pattern "Other"
    (None, "Other", "Referee Ball-Drop", "drop_ball", False),
    ("kick_off", "From Keeper", "Pass", "kick_off", True),              # 4 real cases: event wins, flagged
    (None, "From Corner", "Pass", "restart_unconfirmed", True),         # pattern says corner, no corner event
    (None, "Other", "Pass", "other", False),
])
def test_origin_rules(restart, pattern, first, origin, conflict):
    o = op.classify_origin(S(restart), S(pattern), S(first))
    assert o.tolist() == [origin]
    assert op.origin_pattern_conflict(o, S(pattern)).tolist() == [conflict]


def test_analysis_groups_are_mutually_exclusive_and_exhaustive():
    origins = pd.Series(list(op.ORIGINS) + ["open_play"])
    n_restart = pd.Series([0] * len(op.ORIGINS) + [1])
    g = op.analysis_group(origins, n_restart)
    assert set(g) <= set(op.ANALYSIS_GROUPS) and len(g) == len(origins)
    assert g.iloc[0] == "open_play"
    assert g.iloc[-1] == "excluded_other"                               # open-play origin that contains a restart
    assert (g[origins.isin(op.RESTART_TYPES)] == "restart_origin").all()
    assert (g[origins.isin(["drop_ball", "restart_unconfirmed", "other"])] == "excluded_other").all()


def test_add_context_needs_new_pipeline_columns():
    with pytest.raises(KeyError, match="v2.7"):
        op.add_context(pd.DataFrame({"origin": ["open_play"]}))


def test_extraction_assigns_origin_from_first_own_event(events):
    """The fixture is all Regular Play; turn possession 3's first own event into a corner and
    possession 4's into a penalty, and put a throw-in inside possession 1 (after its first event)."""
    ev = events.copy()
    first3 = ev[(ev["possession"] == 3) & (ev["team"] == ev["possession_team"])].sort_values("index").index[0]
    ev.loc[first3, ["event_type", "pass_type", "play_pattern"]] = ["Pass", "Corner", "From Corner"]
    p = extract_possessions(ev).set_index("possession")
    assert p.loc[3, "origin"] == "corner" and p.loc[3, "start_restart_type"] == "corner"
    assert not p.loc[3, "origin_pattern_conflict"]
    assert p.loc[1, "origin"] == "open_play" and p.loc[1, "n_restart_actions"] == 0
    e5 = ev["event_id"] == "e5"
    ev.loc[e5, "pass_type"] = "Throw-in"                                  # restart *inside* an open-play chain
    p = op.add_context(extract_possessions(ev)).set_index("possession")
    assert p.loc[1, "origin"] == "open_play" and p.loc[1, "n_restart_actions"] == 1
    assert p.loc[1, "analysis_group"] == "excluded_other"               # not silently kept as open play


def test_summary_counts_add_up(events):
    p = extract_possessions(events)
    s = op.classification_summary(p)
    assert s["possessions"].sum() == len(p) and s["share"].sum() == pytest.approx(1.0)
    by_team = op.counts_by(p, "team")
    assert by_team["total"].sum() == len(p)
    assert (by_team[list(op.ANALYSIS_GROUPS)].sum(axis=1) == by_team["total"]).all()


def test_restart_continuation_shares():
    p = pd.DataFrame({"origin": ["corner", "corner", "throw_in", "open_play"], "n_restart_actions": [1, 1, 1, 0],
                      "n_passes": [1, 6, 3, 9]})
    c = op.restart_continuation(p)
    assert c.loc["corner", "possessions"] == 2 and c.loc["corner", "share_2plus_passes"] == 0.5
    assert c.loc["corner", "share_5plus_passes"] == 0.5 and c.loc["throw_in", "median_passes"] == 3
    assert "open_play" not in c.index
