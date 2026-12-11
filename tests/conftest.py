"""Shared fixtures: a tiny, hand-built StatsBomb-shaped match.

The synthetic match is small enough to verify every number by hand, and it
contains the edge cases real data has: events without a player/location,
completed passes (no outcome key), incomplete passes, an own goal, a red card
and a penalty-shootout shot (period 5) that must not count as a match goal.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

HOME, AWAY = {"id": 1, "name": "Home FC"}, {"id": 2, "name": "Away FC"}
H1, H2, H3 = {"id": 10, "name": "Home Keeper"}, {"id": 11, "name": "Home Mid"}, {"id": 12, "name": "Home Striker"}
A1, A2 = {"id": 20, "name": "Away Keeper"}, {"id": 21, "name": "Away Defender"}
H_SUB = {"id": 13, "name": "Home Sub"}


def _event(i, period, ts, etype, team, player=None, location=None, possession=1, poss_team=None, **extra):
    minute_offset = {1: 0, 2: 45, 3: 90, 4: 105, 5: 120}[period]
    h, m, s = ts.split(":")
    e = {
        "id": f"e{i}",
        "index": i,
        "period": period,
        "timestamp": ts,
        "minute": minute_offset + int(m),
        "second": int(float(s)),
        "type": {"id": 0, "name": etype},
        "possession": possession,
        "possession_team": poss_team or team,
        "play_pattern": {"id": 1, "name": "Regular Play"},
        "team": team,
    }
    if player:
        e["player"] = player
        e["position"] = {"id": 1, "name": "Center Midfield"}
    if location is not None:
        e["location"] = location
    e.update(extra)
    return e


def _lineup(players):
    return [{"player": p, "position": {"id": 1, "name": "X"}, "jersey_number": n} for n, p in enumerate(players, 1)]


@pytest.fixture
def raw_events() -> list[dict]:
    return [
        _event(1, 1, "00:00:00.000", "Starting XI", HOME, tactics={"formation": 433, "lineup": _lineup([H1, H2, H3])}),
        _event(2, 1, "00:00:00.000", "Starting XI", AWAY, tactics={"formation": 442, "lineup": _lineup([A1, A2])}),
        _event(3, 1, "00:00:00.000", "Half Start", HOME),  # no player, no location
        # Home possession 1: 0s - 60s. Completed pass (no outcome key) + incomplete pass.
        _event(4, 1, "00:00:01.000", "Pass", HOME, H2, [60.0, 40.0], possession=1,
               **{"pass": {"end_location": [80.0, 30.0], "recipient": H3, "length": 22.4}}),
        _event(5, 1, "00:00:30.000", "Pass", HOME, H3, [80.0, 30.0], possession=1,
               **{"pass": {"end_location": [110.0, 10.0], "outcome": {"id": 9, "name": "Incomplete"}}}),
        # Away possession 2: 60s - 120s. One completed pass.
        _event(6, 1, "00:01:00.000", "Pass", AWAY, A2, [30.0, 40.0], possession=2,
               **{"pass": {"end_location": [50.0, 40.0], "recipient": A1}}),
        # Home possession 3: 120s - 300s (period end). Key pass + goal + saved shot.
        _event(7, 1, "00:02:00.000", "Pass", HOME, H2, [90.0, 40.0], possession=3,
               **{"pass": {"end_location": [110.0, 40.0], "recipient": H3, "goal_assist": True}}),
        _event(8, 1, "00:02:05.000", "Shot", HOME, H3, [110.0, 40.0], possession=3,
               shot={"statsbomb_xg": 0.4, "end_location": [120.0, 38.0, 1.0],
                     "outcome": {"id": 97, "name": "Goal"}, "type": {"id": 87, "name": "Open Play"}}),
        _event(9, 1, "00:03:00.000", "Pass", HOME, H2, [95.0, 30.0], possession=3,
               **{"pass": {"end_location": [105.0, 35.0], "recipient": H3, "shot_assist": True}}),
        _event(10, 1, "00:03:02.000", "Shot", HOME, H3, [105.0, 35.0], possession=3,
               shot={"statsbomb_xg": 0.1, "end_location": [120.0, 40.0, 0.5],
                     "outcome": {"id": 100, "name": "Saved"}, "type": {"id": 87, "name": "Open Play"}}),
        _event(11, 1, "00:05:00.000", "Half End", HOME, possession=3),
        # Period 2. Away possession 4 for the whole half (0 - 120s).
        _event(12, 2, "00:00:00.000", "Half Start", AWAY, possession=4),
        _event(13, 2, "00:00:10.000", "Own Goal Against", HOME, H2, [5.0, 40.0], possession=4, poss_team=AWAY),
        _event(14, 2, "00:00:10.000", "Own Goal For", AWAY, possession=4),
        _event(15, 2, "00:00:20.000", "Shot", AWAY, A2, [100.0, 50.0], possession=4,
               shot={"statsbomb_xg": 0.05, "end_location": [120.0, 30.0],
                     "outcome": {"id": 98, "name": "Off T"}, "type": {"id": 87, "name": "Open Play"}}),
        _event(16, 2, "00:00:40.000", "Substitution", HOME, H2, possession=4, poss_team=AWAY,
               substitution={"replacement": H_SUB, "outcome": {"id": 103, "name": "Tactical"}}),
        _event(17, 2, "00:01:00.000", "Bad Behaviour", AWAY, A2, possession=4,
               bad_behaviour={"card": {"id": 5, "name": "Red Card"}}),
        _event(18, 2, "00:02:00.000", "Half End", AWAY, possession=4),
        # Penalty shootout: must be excluded from match goals/shots.
        _event(19, 5, "00:00:00.000", "Shot", HOME, H3, [108.0, 40.0], possession=5,
               shot={"statsbomb_xg": 0.76, "outcome": {"id": 97, "name": "Goal"}, "type": {"id": 88, "name": "Penalty"}}),
    ]


@pytest.fixture
def raw_lineups() -> list[dict]:
    def player(p, n, started=True):
        reason = "Starting XI" if started else "Substitution - On (Tactical)"
        return {"player_id": p["id"], "player_name": p["name"], "player_nickname": None, "jersey_number": n,
                "country": {"id": 1, "name": "Nowhere"}, "cards": [],
                "positions": [{"position": "X", "from": "00:00", "to": None, "start_reason": reason,
                               "end_reason": "Final Whistle"}]}
    return [
        {"team_id": 1, "team_name": "Home FC",
         "lineup": [player(H1, 1), player(H2, 2), player(H3, 3), player(H_SUB, 4, started=False)]},
        {"team_id": 2, "team_name": "Away FC", "lineup": [player(A1, 1), player(A2, 2)]},
    ]


@pytest.fixture
def statsbomb_cache(tmp_path: Path, raw_events, raw_lineups) -> Path:
    """A cache directory laid out exactly like the StatsBomb repo."""
    (tmp_path / "events").mkdir()
    (tmp_path / "lineups").mkdir()
    (tmp_path / "matches" / "99").mkdir(parents=True)
    (tmp_path / "events" / "1.json").write_text(json.dumps(raw_events), encoding="utf-8")
    (tmp_path / "lineups" / "1.json").write_text(json.dumps(raw_lineups), encoding="utf-8")
    (tmp_path / "competitions.json").write_text(json.dumps([
        {"competition_id": 99, "season_id": 1, "competition_name": "Test League", "season_name": "2000/2001",
         "country_name": "Nowhere", "competition_gender": "male", "competition_youth": False,
         "competition_international": False, "match_available": "2020-01-01", "match_available_360": None}
    ]), encoding="utf-8")
    (tmp_path / "matches" / "99" / "1.json").write_text(json.dumps([
        {"match_id": 1, "match_date": "2000-08-01", "competition": {"competition_id": 99, "competition_name": "Test League"},
         "season": {"season_id": 1, "season_name": "2000/2001"},
         "home_team": {"home_team_id": 1, "home_team_name": "Home FC"},
         "away_team": {"away_team_id": 2, "away_team_name": "Away FC"}, "home_score": 1, "away_score": 1}
    ]), encoding="utf-8")
    return tmp_path
