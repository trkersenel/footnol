"""Possession extraction on the hand-checkable synthetic match (tests/conftest.py).

Possessions in the fixture: 1 Home (e4 complete, e5 incomplete), 2 Away (e6),
3 Home (e7 assist -> e8 goal, e9 -> e10 saved shot), 4 Away in period 2 (opponent
own goal + shot off target). Period 5 (shootout) must be ignored.
"""

from __future__ import annotations

import pandas as pd
import pytest

from footnol.analytics.possessions import (
    OUTCOMES,
    POSSESSION_COLUMNS,
    _end_reason,
    extract_possessions,
    validate_possessions,
    zone,
)
from footnol.data.loader import normalize_events


@pytest.fixture
def events(raw_events) -> pd.DataFrame:
    return normalize_events(raw_events, match_id=1)


@pytest.fixture
def poss(events) -> pd.DataFrame:
    return extract_possessions(events).set_index("possession")


@pytest.mark.parametrize(("xy", "expected"), [
    ((10, 10), "defensive_third_left"), ((60, 40), "middle_third_centre"),
    ((100, 70), "attacking_third_right"), ((80, 80 / 3), "attacking_third_centre"), ((float("nan"), 3), None)])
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
    assert p3.start_zone == "attacking_third_centre"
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
    assert validate_possessions(no_play, p)["excluded_empty_sequences"] == [1]


def test_half_time_admin_events_do_not_stretch_a_possession(events):
    ev = events.copy()
    ev.loc[ev["event_id"] == "e12", "possession"] = 3         # P2 Half Start inherits P1's last id
    p = extract_possessions(ev).set_index("possession")
    assert p.loc[3, "period"] == 1
    assert p.loc[3, "duration_s"] == pytest.approx(62.0)
    assert validate_possessions(ev, p.reset_index())["ids_spanning_periods"] == [3]


def test_report_reconciles_passes(events):
    p = extract_possessions(events)
    rep = validate_possessions(events, p)
    assert rep["errors"] == []
    assert rep["passes_outside_own_possessions"] == {"Away FC": 0, "Home FC": 0}
    assert rep["extracted"] == 4
    assert rep["reconciliation"]["shots"] == (3, 3) and rep["reconciliation"]["goals"] == (2, 2)


def test_validation_flags_duplicates_and_missing_timestamps(events):
    bad = events.copy()
    bad.loc[bad["event_id"] == "e5", "event_id"] = "e4"
    bad.loc[bad["event_id"] == "e6", "time_seconds"] = float("nan")
    rep = validate_possessions(bad, extract_possessions(events))
    assert any("duplicate" in e for e in rep["errors"])
    assert any("timestamp" in e for e in rep["errors"])
    assert rep["duplicate_event_ids"] == 1 and rep["missing_timestamps"] == 1


def test_outcome_categories_cover_every_end_reason(events):
    p = extract_possessions(events)
    assert set(p["outcome"]) <= set(OUTCOMES)
    assert p["outcome"].tolist() == ["turnover", "turnover", "goal", "goal"]


@pytest.mark.parametrize(("args", "expected"), [
    ((True, True, "A", "B", "Regular Play"), "goal"),
    ((False, True, "A", "B", "Regular Play"), "shot_no_goal"),
    ((False, False, "A", None, None), "period_end"),
    ((False, False, "A", "A", "From Throw In"), "out_of_play_retained"),
    ((False, False, "A", "A", "From Free Kick"), "foul_won"),
    ((False, False, "A", "B", "From Goal Kick"), "out_of_play"),
    ((False, False, "A", "B", "From Free Kick"), "foul_or_offside_conceded"),
    ((False, False, "A", "B", "From Counter"), "turnover"),
    ((False, False, "A", "B", "Other"), "other"),
])
def test_end_reason_rules(args, expected):
    assert _end_reason(*args) == expected


@pytest.mark.integration
def test_real_arsenal_match_if_cached():
    from footnol.analytics.basic_metrics import team_match_summary
    from footnol.data.loader import StatsBombLoader

    loader = StatsBombLoader(allow_download=False)
    if not loader.is_cached("events/3754171.json"):
        pytest.skip("real StatsBomb match not cached")
    events = loader.events(3754171)
    p = extract_possessions(events)
    rep = validate_possessions(events, p)
    assert rep["errors"] == [] and rep["excluded_empty_sequences"] == [1]
    totals = p.groupby("team")[["n_shots", "xg"]].sum()
    ts = team_match_summary(events)
    assert (totals["n_shots"] == ts["shots"]).all()
    assert int(p.loc[p["team"] == "Arsenal", "has_goal"].sum()) == 3                # Arsenal 3-0
    # passes inside own possessions + passes made outside them = all passes
    outside = rep["passes_outside_own_possessions"]
    assert all(p[p["team"] == t]["n_passes"].sum() + outside[t] == ts.loc[t, "passes"] for t in ts.index)


def test_shot_by_team_without_possession_is_recorded_on_the_chain(events):
    ev = events.copy()
    # Away shoots inside Home's possession 3 (a quick transition before a new chain opens)
    row = ev[ev["event_id"] == "e10"].copy()
    row["event_id"], row["index"], row["team"], row["team_id"] = "x1", 10.5, "Away FC", 2
    row["shot_xg"], row["shot_outcome"] = 0.2, "Goal"
    ev = pd.concat([ev, row]).sort_values("index").reset_index(drop=True)
    p = extract_possessions(ev).set_index("possession")
    assert p.loc[3, "n_shots"] == 2                                    # Home's own shots unchanged
    assert p.loc[3, "n_opponent_shots"] == 1 and p.loc[3, "opponent_goal"]
    assert p.loc[3, "opponent_xg"] == pytest.approx(0.2)
    rep = validate_possessions(ev, p.reset_index())
    assert rep["errors"] == [] and rep["reconciliation"]["shots"] == (4, 4)


def test_own_goal_for_team_without_possession_is_an_opponent_goal(events):
    """Real case (match 3754208): Liverpool win the ball inside City's possession chain and
    Mangala's clearance goes in before StatsBomb opens a new possession."""
    ev = events.copy()
    pair = ev[ev["event_id"] == "e10"].copy()
    og_against = pair.assign(event_id="x2", index=10.5, event_type="Own Goal Against",
                             team="Home FC", team_id=1, shot_outcome=None, shot_xg=None)
    og_for = pair.assign(event_id="x3", index=10.6, event_type="Own Goal For",
                         team="Away FC", team_id=2, shot_outcome=None, shot_xg=None, player=None)
    ev = pd.concat([ev, og_against, og_for]).sort_values("index").reset_index(drop=True)
    p = extract_possessions(ev).set_index("possession")
    assert p.loc[3, "team"] == "Home FC" and p.loc[3, "opponent_goal"]
    assert p.loc[3, "n_opponent_shots"] == 0                          # an own goal is not a shot
    rep = validate_possessions(ev, p.reset_index())
    assert rep["errors"] == []
    assert rep["reconciliation"]["goals"][0] == rep["reconciliation"]["goals"][1]


def test_opponent_chain_shots_describes_the_transition(events):
    from footnol.analytics.possessions import OPPONENT_CHAIN_SHOT_COLUMNS, opponent_chain_shots
    assert opponent_chain_shots(events).empty                         # fixture has none
    ev = events.copy()
    e9 = ev[ev["event_id"] == "e9"].iloc[0]                           # Home pass inside possession 3
    rec = ev[ev["event_id"] == "e10"].copy().assign(
        event_id="r1", index=9.3, event_type="Ball Recovery", team="Away FC", team_id=2,
        location_x=90.0, location_y=30.0, time_seconds=e9["time_seconds"] + 0.5, shot_xg=None, shot_outcome=None)
    shot = ev[ev["event_id"] == "e10"].copy().assign(
        event_id="s1", index=9.6, team="Away FC", team_id=2, time_seconds=e9["time_seconds"] + 1.5,
        shot_xg=0.3, shot_outcome="Goal")
    ev = pd.concat([ev, rec, shot]).sort_values("index").reset_index(drop=True)
    t = opponent_chain_shots(ev)
    assert list(t.columns) == OPPONENT_CHAIN_SHOT_COLUMNS and len(t) == 1
    r = t.iloc[0]
    assert (r["possession_team"], r["shooting_team"]) == ("Home FC", "Away FC")
    assert r["last_control_event"] == "Pass" and r["regain_event"] == "Ball Recovery"
    assert r["regain_x"] == 90.0 and r["n_shooting_team_actions"] == 1 and r["goal"]
    assert r["time_regain_to_shot_s"] == pytest.approx(1.0) and r["time_loss_to_shot_s"] == pytest.approx(1.5)



# --- Day 2 follow-up 2: goal equality, single match, outcome naming, streaming -------------------

def _second_match(events: pd.DataFrame, match_id: int = 2) -> pd.DataFrame:
    other = events.copy()
    other["match_id"] = match_id
    other["event_id"] = other["event_id"] + f"_m{match_id}"
    return other


def test_extract_possessions_refuses_more_than_one_match(events):
    both = pd.concat([events, _second_match(events)], ignore_index=True)
    with pytest.raises(ValueError, match="exactly one match"):
        extract_possessions(both)
    with pytest.raises(ValueError, match="exactly one match"):
        validate_possessions(both, extract_possessions(events))


def test_extract_possessions_refuses_missing_match_ids(events):
    ev = events.copy()
    ev.loc[ev.index[0], "match_id"] = None
    with pytest.raises(ValueError, match="missing ids"):
        extract_possessions(ev)
    with pytest.raises(ValueError, match="no match_id"):
        extract_possessions(events.drop(columns="match_id"))


def test_goal_counts_not_flags(events):
    """Two goals in one chain count 2 (a boolean would count 1 and break the equality check)."""
    ev = events.copy()
    extra = ev[ev["event_id"] == "e10"].copy().assign(event_id="g2", shot_outcome="Goal")
    ev = pd.concat([ev[ev["event_id"] != "e10"], extra]).sort_values("index").reset_index(drop=True)
    p = extract_possessions(ev).set_index("possession")
    assert p.loc[3, "n_goals"] == 2 and p.loc[3, "has_goal"]
    assert p.loc[4, "n_opponent_goals"] == 0 and p.loc[4, "n_goals"] == 1      # Away's own goal for
    rep = validate_possessions(ev, p.reset_index())
    assert rep["errors"] == [] and rep["reconciliation"]["goals"] == (3, 3)


@pytest.mark.parametrize("delta", [-1, +1])
def test_goal_reconciliation_is_an_equality(events, poss, delta):
    bad = poss.reset_index()
    bad.loc[bad["possession"] == 3, "n_goals"] += delta                    # a lost or a double-counted goal
    rep = validate_possessions(events, bad)
    assert any("goals in possessions != goals in events" in e for e in rep["errors"])


def test_outcome_label_for_shot_without_goal(events):
    ev = events[~events["event_id"].isin(["e8"])]                          # possession 3: saved shot only
    p = extract_possessions(ev).set_index("possession")
    assert p.loc[3, "outcome"] == "shot_no_goal" and p.loc[3, "has_shot"] and not p.loc[3, "has_goal"]
    assert "shot" not in OUTCOMES and "shot_no_goal" in OUTCOMES


def test_opponent_chain_shots_per_match_equals_whole_and_needs_only_listed_columns(events):
    from footnol.analytics.possessions import OPPONENT_CHAIN_SHOT_EVENT_COLUMNS, opponent_chain_shots
    ev = events.copy()
    shot = ev[ev["event_id"] == "e10"].copy().assign(event_id="s1", index=9.6, team="Away FC", team_id=2,
                                                     shot_outcome="Off T")
    ev = pd.concat([ev, shot]).sort_values("index").reset_index(drop=True)
    both = pd.concat([ev, _second_match(ev)], ignore_index=True)
    whole = opponent_chain_shots(both)
    per_match = pd.concat([opponent_chain_shots(g) for _, g in both.groupby("match_id")], ignore_index=True)
    pd.testing.assert_frame_equal(whole.reset_index(drop=True), per_match)
    slim = opponent_chain_shots(both[OPPONENT_CHAIN_SHOT_EVENT_COLUMNS])
    pd.testing.assert_frame_equal(whole, slim)
    assert len(whole) == 2 and set(whole["match_id"]) == {1, 2}


def test_ordered_path_features_hand_checked(poss):
    """Possession 1: (60,40) -> pass -> (80,30), then an incomplete pass from (80,30).
    Possession 3: (90,40) -> (110,40), shot (110,40), (95,30) -> (105,35), shot (105,35)."""
    p1, p3 = poss.loc[1], poss.loc[3]
    assert p1["forward_distance"] == pytest.approx(20.0) and p1["lateral_distance"] == pytest.approx(10.0)
    assert p1["n_final_third_entries"] == 1 and p1["central_share"] == pytest.approx(1.0)
    assert p1["mean_pass_length"] == pytest.approx(22.4) and p1["n_long_passes"] == 0   # e5 has no length
    assert p3["forward_distance"] == pytest.approx(30.0) and p3["lateral_distance"] == pytest.approx(15.0)
    assert p3["n_final_third_entries"] == 0                                    # starts inside the final third
    assert pd.isna(p3["mean_pass_length"])                                     # lengths absent in the fixture


def test_long_pass_count_uses_35_yards(events):
    ev = events.copy()
    ev.loc[ev["event_id"] == "e4", "pass_length"] = 35.0                   # exactly the threshold
    ev.loc[ev["event_id"] == "e5", "pass_length"] = 34.9
    p = extract_possessions(ev).set_index("possession")
    assert p.loc[1, "n_long_passes"] == 1 and p.loc[1, "mean_pass_length"] == pytest.approx(34.95)


def test_ordered_path_follows_event_order(events):
    from footnol.analytics.possessions import ordered_path
    path = ordered_path(events, 1)
    assert list(zip(path["x"], path["y"], strict=True)) == [(60.0, 40.0), (80.0, 30.0), (80.0, 30.0)]
    with pytest.raises(ValueError, match="no own on-ball"):
        ordered_path(events, 99)


def test_path_length_backward_and_net_progression(poss):
    """Possession 3 path: (90,40)->(110,40)->(110,40)->(95,30)->(105,35)->(105,35)."""
    p3 = poss.loc[3]
    assert p3["backward_distance"] == pytest.approx(15.0)
    assert p3["forward_distance"] - p3["backward_distance"] == pytest.approx(p3["path_net_progression"])
    assert p3["path_net_progression"] == pytest.approx(15.0)
    assert p3["path_length"] == pytest.approx(20.0 + (15**2 + 10**2) ** 0.5 + (10**2 + 5**2) ** 0.5)
    assert poss.loc[1, "path_length"] == pytest.approx((20**2 + 10**2) ** 0.5)
    assert poss["start_index"].is_monotonic_increasing
