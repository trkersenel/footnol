"""Day 6: regain zones and the joined context table."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from footnol.analytics import context as cx
from footnol.analytics import regain_context as rc
from tests.test_context import table as context_table


def test_thirds_keep_missing_and_boundaries():
    x = pd.Series([0.0, 39.99, 40.0, 79.9, 80.0, 120.0, np.nan])
    t = rc.third(x)
    assert t.tolist()[:6] == ["defensive", "defensive", "middle", "middle", "attacking", "attacking"]
    assert pd.isna(t.iloc[6])                                          # never treated as 0
    q = rc.third(pd.Series([29.9, 30.0, 60.0, 90.0]), rc.QUARTER_EDGES, ("q1", "q2", "q3", "q4"))
    assert q.tolist() == ["q1", "q2", "q3", "q4"]


def test_zone_and_distance():
    z = rc.zone(pd.Series([10.0, 100.0, np.nan]), pd.Series([5.0, 40.0, 40.0]))
    assert z.tolist()[:2] == ["defensive/left", "attacking/centre"] and pd.isna(z.iloc[2])
    assert rc.distance_to_goal(pd.Series([120.0, 0.0]), pd.Series([40.0, 40.0])).tolist() == [0.0, 120.0]


def _regains(p):
    return pd.DataFrame({"match_id": p["match_id"], "possession": p["possession"], "team": p["team"],
                         "regain_type": "ball_recovery", "regain_x": np.linspace(10, 110, len(p)),
                         "regain_y": 40.0, "first_event_x": 50.0, "first_event_y": 40.0,
                         "prev_end_x": np.nan, "prev_end_y": np.nan})


def test_join_is_one_to_one_and_keeps_pre_possession_context():
    """Red card for A before possession 4 (context test table): numbers must survive the join."""
    p, m, reds = context_table()
    ctx = cx.add_context(p, m, reds)
    out = rc.add_regain_context(ctx, _regains(p))
    assert len(out) == len(p)
    assert out.set_index("possession").loc[4, "numbers"] == "down"
    assert out["regain_third"].tolist()[0] == "defensive" and out["regain_third"].tolist()[-1] == "attacking"
    assert out["prev_end_third"].isna().all()                          # missing stays missing
    with pytest.raises(ValueError, match="1:1"):
        rc.add_regain_context(ctx, _regains(p).iloc[1:])
    with pytest.raises(ValueError, match="duplicate"):
        rc.add_regain_context(ctx, pd.concat([_regains(p), _regains(p).iloc[:1]]))
