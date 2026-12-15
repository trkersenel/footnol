"""Match context of each possession, computed from information available *before* it starts (Day 5).

Every context variable refers to the possession team at the moment of its first own on-ball event
(StatsBomb event ``index``, column ``start_index``, pipeline >= 2.8):

* ``is_home``, ``opponent`` - from the match metadata; a possession whose team is neither the home
  nor the away team raises (no silent repair).
* ``goals_for_before``, ``goals_against_before``, ``score_diff_before``, ``game_state`` - goals of all
  *earlier* possessions of the match (``n_goals`` to the possession team, ``n_opponent_goals`` to the
  other team). The current possession's goals are excluded. The input must be the **complete**
  possession table of each match (restart possessions included): the final totals are checked against
  the official score and a mismatch raises.
* ``match_minute`` = (period - 1) x 45 + period clock / 60, from the repaired monotonic period clock
  (``start_clock_s``); stoppage time keeps counting (a first-half minute can exceed 45).
  ``minute_window`` = 15-minute windows inside each period (the last one includes stoppage time).
* ``reds_for_before``, ``reds_against_before``, ``player_balance``, ``numbers`` - dismissals (Red Card,
  Second Yellow on a Foul Committed or Bad Behaviour event) with a smaller event index than the
  possession's first own event. ``player_balance`` = opponent's dismissals - own dismissals.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DISMISSAL_CARDS = frozenset({"Red Card", "Second Yellow"})
MINUTE_WINDOWS = ("P1 0-15", "P1 15-30", "P1 30-45+", "P2 45-60", "P2 60-75", "P2 75-90+")
GAME_STATES = ("trailing", "level", "leading")
CONTEXT_COLUMNS = ["is_home", "opponent", "goals_for_before", "goals_against_before", "score_diff_before",
                   "game_state", "match_minute", "minute_window", "reds_for_before", "reds_against_before",
                   "player_balance", "numbers"]


def dismissals(events: pd.DataFrame) -> pd.DataFrame:
    """Sendings-off of one or more matches: match_id, index, team, card (periods 1-4)."""
    need = {"match_id", "index", "period", "team", "card"}
    if need - set(events.columns):
        raise KeyError(f"events need {sorted(need)}")
    ev = events[(events["period"] < 5) & events["card"].isin(DISMISSAL_CARDS)]
    return ev[["match_id", "index", "team", "card"]].reset_index(drop=True)


def minute_window(period: pd.Series, clock_s: pd.Series) -> pd.Series:
    """15-minute window inside the period (periods 1 and 2; extra time is not in league data)."""
    if not period.isin([1, 2]).all():
        raise ValueError("minute windows are defined for periods 1 and 2 only")
    w = np.minimum((clock_s.to_numpy() // 900).astype(int), 2)
    first, second = np.array(MINUTE_WINDOWS[:3]), np.array(MINUTE_WINDOWS[3:])
    return pd.Series(np.where(period.to_numpy() == 1, first[w], second[w]), index=period.index)


def add_context(possessions: pd.DataFrame, matches: pd.DataFrame, sent_off: pd.DataFrame) -> pd.DataFrame:
    """Add :data:`CONTEXT_COLUMNS`. ``possessions`` = complete possession tables of the matches;
    ``matches`` needs match_id, home_team, away_team, home_score, away_score; ``sent_off`` from
    :func:`dismissals`."""
    need_m = {"match_id", "home_team", "away_team", "home_score", "away_score"}
    if need_m - set(matches.columns):
        raise KeyError(f"matches need {sorted(need_m)}")
    need_p = {"match_id", "possession", "team", "period", "start_index", "start_clock_s", "n_goals",
              "n_opponent_goals"}
    if need_p - set(possessions.columns):
        raise KeyError(f"possessions need {sorted(need_p - set(possessions.columns))} (pipeline >= 2.8)")
    p = possessions.merge(matches[list(need_m)], on="match_id", how="left", validate="many_to_one")
    if p["home_team"].isna().any():
        raise ValueError("possessions from matches missing in the match table")
    home = p["team"] == p["home_team"]
    away = p["team"] == p["away_team"]
    if not (home | away).all():
        bad = p.loc[~(home | away), ["match_id", "team"]].drop_duplicates().head(3).to_dict("records")
        raise ValueError(f"possession team is neither home nor away team: {bad}")
    p = p.assign(is_home=home.to_numpy(), opponent=np.where(home, p["away_team"], p["home_team"]))

    # score before each possession, in event order
    p = p.sort_values(["match_id", "start_index"], kind="stable")
    home_goals = np.where(p["is_home"], p["n_goals"], p["n_opponent_goals"])
    away_goals = np.where(p["is_home"], p["n_opponent_goals"], p["n_goals"])
    tot = p.assign(_h=home_goals, _a=away_goals).groupby("match_id")[["_h", "_a"]].sum()
    official = matches.set_index("match_id").loc[tot.index, ["home_score", "away_score"]]
    mismatch = (tot["_h"].to_numpy() != official["home_score"].to_numpy()) | (
        tot["_a"].to_numpy() != official["away_score"].to_numpy())
    if mismatch.any():
        raise ValueError(f"goals in possession tables differ from the official score in matches "
                         f"{list(tot.index[mismatch][:5])}: pass the complete possession table")
    g = p.assign(_h=home_goals, _a=away_goals).groupby("match_id")
    h_before = (g["_h"].cumsum() - home_goals).to_numpy()
    a_before = (g["_a"].cumsum() - away_goals).to_numpy()
    p["goals_for_before"] = np.where(p["is_home"], h_before, a_before).astype(int)
    p["goals_against_before"] = np.where(p["is_home"], a_before, h_before).astype(int)
    p["score_diff_before"] = p["goals_for_before"] - p["goals_against_before"]
    p["game_state"] = np.select([p["score_diff_before"] > 0, p["score_diff_before"] < 0],
                                ["leading", "trailing"], "level")

    # time
    p["match_minute"] = (p["period"] - 1) * 45 + p["start_clock_s"] / 60.0
    p["minute_window"] = minute_window(p["period"], p["start_clock_s"])

    # numbers on the pitch: dismissals strictly before the possession's first own event
    p["reds_for_before"] = 0
    p["reds_against_before"] = 0
    for mid, d in sent_off.groupby("match_id"):
        rows = p["match_id"] == mid
        if not rows.any():
            continue
        start = p.loc[rows, "start_index"].to_numpy()
        team = p.loc[rows, "team"].to_numpy()
        for idx, t in zip(d["index"].to_numpy(), d["team"].to_numpy(), strict=True):
            before = start > idx
            p.loc[rows, "reds_for_before"] += (before & (team == t)).astype(int)
            p.loc[rows, "reds_against_before"] += (before & (team != t)).astype(int)
    p["player_balance"] = p["reds_against_before"] - p["reds_for_before"]
    p["numbers"] = np.select([p["player_balance"] > 0, p["player_balance"] < 0], ["up", "down"], "even")
    return p.drop(columns=["home_team", "away_team", "home_score", "away_score"]).sort_index()


def missingness(df: pd.DataFrame, columns=CONTEXT_COLUMNS) -> pd.Series:
    """Missing values per context column (nothing is imputed)."""
    return df[list(columns)].isna().sum()
