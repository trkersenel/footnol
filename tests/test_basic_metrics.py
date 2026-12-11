"""Tests for footnol.analytics.basic_metrics on the hand-checkable synthetic match.

Expected values are derived by hand from tests/conftest.py:
* Home passes e4 (complete), e5 (Incomplete), e7 (goal assist), e9 (shot assist)
  -> 4 attempts, 3 completed. Away pass e6 (complete) -> 1/1.
* Home shots e8 (Goal, xG .4) and e10 (Saved, xG .1); Away e15 (Off T, xG .05).
  e19 is a period-5 shootout goal and must be ignored.
* Away scores through "Own Goal For" (e14) -> final score 1-1.
"""

from __future__ import annotations

import pandas as pd
import pytest

from footnol.analytics import basic_metrics as bm
from footnol.data.loader import normalize_events


@pytest.fixture
def events(raw_events) -> pd.DataFrame:
    return normalize_events(raw_events, match_id=1)


def test_completed_pass_mask_uses_missing_outcome(events):
    passes = bm.pass_events(events)
    assert len(passes) == 5
    assert bm.is_completed_pass(passes).sum() == 4
    assert set(passes.loc[~bm.is_completed_pass(passes), "event_id"]) == {"e5"}


def test_team_pass_completion(events):
    ts = bm.team_match_summary(events)
    assert ts.loc["Home FC", "passes"] == 4
    assert ts.loc["Home FC", "passes_completed"] == 3
    assert ts.loc["Home FC", "pass_completion_pct"] == 75.0
    assert ts.loc["Away FC", "pass_completion_pct"] == 100.0


def test_open_play_only_excludes_set_pieces(events):
    events = events.copy()
    events.loc[events["event_id"] == "e4", "pass_type"] = "Throw-in"
    ts = bm.team_match_summary(events, open_play_only=True)
    assert ts.loc["Home FC", "passes"] == 3
    assert ts.loc["Home FC", "passes_completed"] == 2


def test_shots_on_target_goals_and_shootout_exclusion(events):
    ts = bm.team_match_summary(events)
    assert ts.loc["Home FC", "shots"] == 2              # shootout kick (period 5) excluded
    assert ts.loc["Home FC", "shots_on_target"] == 2    # Goal + Saved
    assert ts.loc["Home FC", "goals"] == 1
    assert ts.loc["Home FC", "xg"] == pytest.approx(0.5)
    assert ts.loc["Away FC", "shots_on_target"] == 0    # Off T
    assert ts.loc["Away FC", "goals"] == 1              # own goal credited to beneficiary
    assert ts.loc["Away FC", "own_goals_for"] == 1


@pytest.mark.parametrize(
    ("outcome", "on_target"),
    [("Goal", True), ("Saved", True), ("Saved To Post", True), ("Saved Off T", False),
     ("Post", False), ("Off T", False), ("Blocked", False), ("Wayward", False)],
)
def test_on_target_definition(outcome, on_target):
    assert bm.is_on_target(pd.DataFrame({"shot_outcome": [outcome]})).item() is on_target


def test_possession_by_passes(events):
    share = bm.possession_share_by_passes(events)
    assert share["Home FC"] == pytest.approx(80.0)
    assert share.sum() == pytest.approx(100.0)


def test_possession_by_time(events):
    # P1: Home 0-60s, Away 60-120s, Home 120-300s; P2: Away 0-120s -> 240 vs 180 seconds.
    share = bm.possession_share_by_time(events)
    assert share["Home FC"] == pytest.approx(100 * 240 / 420)
    assert share["Away FC"] == pytest.approx(100 * 180 / 420)


def test_player_minutes_subs_and_red_cards(events):
    minutes = bm.player_minutes(events).set_index("player")["minutes"]
    assert minutes["Home Keeper"] == 7.0                 # 300 s + 120 s
    assert minutes["Home Mid"] == pytest.approx(5.7)     # subbed at P2 00:40 -> 340 s
    assert minutes["Home Sub"] == pytest.approx(1.3)     # on at P2 00:40 -> 80 s
    assert minutes["Away Defender"] == 6.0               # red card at P2 01:00 -> 360 s


def test_player_summary_assists_key_passes_goals(events):
    ps = bm.player_match_summary(events).set_index("player")
    assert ps.loc["Home Mid", "passes"] == 3
    assert ps.loc["Home Mid", "assists"] == 1
    assert ps.loc["Home Mid", "key_passes"] == 1
    assert ps.loc["Home Mid", "chances_created"] == 2
    assert ps.loc["Home Striker", "goals"] == 1          # shootout goal not counted
    assert ps.loc["Home Striker", "shots"] == 2
    assert ps.loc["Home Striker", "pass_completion_pct"] == 0.0
    assert pd.isna(ps.loc["Home Keeper", "pass_completion_pct"])  # 0 passes -> NaN, not 0 %
    assert ps.loc["Home Mid", "goals"] == 0              # own goals are not credited as goals


def test_aggregate_player_summaries_recomputes_percentages(events):
    one = bm.player_match_summary(events)
    two = one.assign(match_id=2)
    agg = bm.aggregate_player_summaries([one, two]).set_index("player")
    assert agg.loc["Home Mid", "matches"] == 2
    assert agg.loc["Home Mid", "passes"] == 6
    assert agg.loc["Home Striker", "pass_completion_pct"] == 0.0


def test_reconcile_goals(events):
    ts = bm.team_match_summary(events)
    match = {"match_id": 1, "home_team": "Home FC", "away_team": "Away FC", "home_score": 1, "away_score": 1}
    assert bm.reconcile_goals(ts, match) == {"Home FC": (1, 1), "Away FC": (1, 1)}
    with pytest.raises(ValueError, match="goal mismatch"):
        bm.reconcile_goals(ts, {**match, "home_score": 2})


def test_period_clock_repairs_backward_timestamps(events):
    broken = events.copy()
    broken.loc[broken["event_id"] == "e9", "time_seconds"] = 0.5   # glitch: 00:00:00.5 in the middle of P1
    assert bm.count_clock_anomalies(broken) == 1
    clock = bm.period_clock(broken)
    assert clock[broken["event_id"] == "e9"].item() == pytest.approx(125.0)  # held at previous event (e8)
    assert bm.possession_share_by_time(broken)["Home FC"] == pytest.approx(100 * 240 / 420)
