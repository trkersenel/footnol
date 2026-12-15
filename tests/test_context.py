"""Day 5: context computed before each possession starts."""

from __future__ import annotations

import pandas as pd
import pytest

from footnol.analytics import context as cx


def table():
    """Home H v away A, 2-1. H scores in possession 2 (one goal), A in 4, H again in 6 (own goal by A,
    credited to H's chain as n_goals). A red card for A at event index 45 (between possessions 3 and 4)."""
    p = pd.DataFrame({
        "match_id": [1] * 7, "possession": range(1, 8), "team": ["H", "H", "A", "A", "H", "H", "A"],
        "period": [1, 1, 1, 2, 2, 2, 2], "start_index": [10, 20, 40, 50, 60, 70, 80],
        "start_clock_s": [0.0, 300, 1000, 10, 950, 2000, 2900],
        "n_goals": [0, 1, 0, 1, 0, 1, 0], "n_opponent_goals": [0] * 7})
    m = pd.DataFrame({"match_id": [1], "home_team": ["H"], "away_team": ["A"], "home_score": [2], "away_score": [1]})
    reds = pd.DataFrame({"match_id": [1], "index": [45], "team": ["A"], "card": ["Red Card"]})
    return p, m, reds


def test_score_state_excludes_the_current_possession():
    p, m, reds = table()
    c = cx.add_context(p, m, reds)
    # from the possession team's side: possession 3 is A's, when H already led 1-0
    assert c["goals_for_before"].tolist() == [0, 0, 0, 0, 1, 1, 1]
    assert c["goals_against_before"].tolist() == [0, 0, 1, 1, 1, 1, 2]
    assert c["game_state"].tolist() == ["level", "level", "trailing", "trailing", "level", "level", "trailing"]


def test_score_state_follows_event_order_not_row_order():
    p, m, reds = table()
    c = cx.add_context(p.sample(frac=1.0, random_state=3), m, reds).sort_values("possession")
    assert c["score_diff_before"].tolist() == [0, 0, -1, -1, 0, 0, -1]


def test_home_away_and_opponent():
    p, m, reds = table()
    c = cx.add_context(p, m, reds)
    assert c["is_home"].tolist() == [True, True, False, False, True, True, False]
    assert c["opponent"].tolist() == ["A", "A", "H", "H", "A", "A", "H"]
    with pytest.raises(ValueError, match="neither home nor away"):
        cx.add_context(p.assign(team=["H", "H", "X", "A", "H", "H", "A"]), m, reds)
    with pytest.raises(ValueError, match="missing in the match table"):
        cx.add_context(p.assign(match_id=2), m, reds)


def test_incomplete_table_is_refused():
    p, m, reds = table()
    with pytest.raises(ValueError, match="official score"):
        cx.add_context(p[p["possession"] != 6], m, reds)        # a goal possession is missing


def test_red_card_counts_only_before_the_possession():
    p, m, reds = table()
    c = cx.add_context(p, m, reds)
    assert c["reds_for_before"].tolist() == [0, 0, 0, 1, 0, 0, 1]
    assert c["reds_against_before"].tolist() == [0, 0, 0, 0, 1, 1, 0]
    assert c["numbers"].tolist() == ["even", "even", "even", "down", "up", "up", "down"]
    at = cx.add_context(p, m, reds.assign(index=40))           # card at the possession's first event
    assert at.loc[at["possession"] == 3, "reds_for_before"].item() == 0


def test_minute_and_windows():
    p, m, reds = table()
    c = cx.add_context(p, m, reds)
    assert c["match_minute"].tolist() == pytest.approx([0, 5, 1000 / 60, 45 + 10 / 60, 45 + 950 / 60,
                                                          45 + 2000 / 60, 45 + 2900 / 60])
    assert c["minute_window"].tolist() == ["P1 0-15", "P1 0-15", "P1 15-30", "P2 45-60", "P2 60-75",
                                           "P2 75-90+", "P2 75-90+"]
    with pytest.raises(ValueError, match="periods 1 and 2"):
        cx.minute_window(pd.Series([3]), pd.Series([0.0]))


def test_dismissals_and_missingness():
    ev = pd.DataFrame({"match_id": [1, 1, 1, 1], "index": [5, 6, 7, 8], "period": [1, 2, 2, 5],
                       "team": ["A", "H", "A", "H"], "card": ["Yellow Card", "Second Yellow", "Red Card", "Red Card"]})
    d = cx.dismissals(ev)
    assert d["index"].tolist() == [6, 7]                         # yellow and shoot-out excluded
    p, m, _ = table()
    assert cx.missingness(cx.add_context(p, m, d)).sum() == 0
