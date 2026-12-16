"""Regain location and starting context for every possession (Day 6).

Joins three things that already exist, without recomputing them:
* context before the possession (``context.add_context``: score, minute, home/away, opponent, numbers),
* the regain label and its locations (``regains.classify_match``),
* Day 5 directness outcomes (``directness.add_directness``),
and adds zones. Locations are in the possession team's frame (0 = own goal line, 120 = opponent's).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from footnol.analytics.possessions import X_EDGES, Y_EDGES

THIRDS = ("defensive", "middle", "attacking")
CHANNELS = ("left", "centre", "right")
QUARTER_EDGES = (30.0, 60.0, 90.0)
OPPONENT_GOAL = (120.0, 40.0)


def third(x: pd.Series, edges=X_EDGES, labels=THIRDS) -> pd.Series:
    """Pitch band of x; NaN stays NaN (never treated as 0). x = edge goes to the higher band."""
    bins = [-np.inf, *edges, np.inf]
    out = pd.cut(x, bins=bins, labels=list(labels), right=False)
    return out.astype(object).where(x.notna(), None)


def zone(x: pd.Series, y: pd.Series) -> pd.Series:
    """3 x 3 zone 'third/channel' (channels at y = 26.67 / 53.33, y = 0 on the team's left)."""
    t = third(x)
    c = pd.cut(y, bins=[-np.inf, *Y_EDGES, np.inf], labels=list(CHANNELS), right=False).astype(object)
    out = t.astype(str) + "/" + c.astype(str)
    return out.where(x.notna() & y.notna(), None)


def distance_to_goal(x: pd.Series, y: pd.Series) -> pd.Series:
    return np.hypot(OPPONENT_GOAL[0] - x, OPPONENT_GOAL[1] - y)


def add_regain_context(possessions: pd.DataFrame, regains: pd.DataFrame) -> pd.DataFrame:
    """One row per possession: possessions (already with context.add_context and open_play.add_context)
    joined 1:1 with the regain table, plus zone variables for the regain location, the first own event
    and the previous possession's end. Raises if a possession lacks a regain row or vice versa."""
    key = ["match_id", "possession"]
    if possessions.duplicated(key).any() or regains.duplicated(key).any():
        raise ValueError("duplicate (match_id, possession) keys")
    r = regains.drop(columns=["team"])
    p = possessions.merge(r, on=key, how="outer", validate="one_to_one", indicator=True)
    if (p["_merge"] != "both").any():
        raise ValueError(f"{int((p['_merge'] != 'both').sum())} possessions without a 1:1 regain row")
    p = p.drop(columns="_merge")
    p["regain_third"] = third(p["regain_x"])
    p["regain_zone"] = zone(p["regain_x"], p["regain_y"])
    p["regain_quarter"] = third(p["regain_x"], QUARTER_EDGES, ("q1", "q2", "q3", "q4"))
    p["regain_half"] = third(p["regain_x"], (60.0,), ("own_half", "opponent_half"))
    p["regain_distance_to_goal"] = distance_to_goal(p["regain_x"], p["regain_y"])
    p["first_event_third"] = third(p["first_event_x"])
    p["prev_end_third"] = third(p["prev_end_x"])
    return p
