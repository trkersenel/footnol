"""Open-play vs restart classification of possessions (Day 4).

Rules (documented in docs/OPEN_PLAY_METHODOLOGY.md), from StatsBomb's own event structure:

1. **Restart action.** An event is a restart action when StatsBomb types it so:
   a pass with ``pass.type`` Corner / Free Kick / Throw-in / Goal Kick / Kick Off, or a shot with
   ``shot.type`` Penalty / Free Kick / Corner / Kick Off (a restart taken as a direct shot).
   Location and event counts are never used.
2. **Origin** of a possession = the restart type of its first own on-ball event, if that event is a
   restart action. Otherwise: ``drop_ball`` for a Referee Ball-Drop, ``open_play`` for the play
   patterns Regular Play / From Counter / From Keeper, ``restart_unconfirmed`` when the play pattern
   names a restart but no restart action starts the chain, else ``other``.
3. ``play_pattern`` is a second source: a disagreement with the origin is flagged
   (``origin_pattern_conflict``), never silently resolved.
4. **Analysis group** (mutually exclusive): ``open_play`` (origin open play and no restart action
   anywhere in the chain), ``restart_origin`` (origin is a restart type), ``excluded_other``
   (drop balls, restart_unconfirmed, other, and open-play-origin chains that contain a restart).

In the 2015/16 Premier League every one of the 39,427 restart actions is the first event of its
possession (StatsBomb opens a new possession at each restart), so "open-play origin but contains a
restart" is empty there; the rule still exists so another dataset cannot slip such chains into open play.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RESTART_PASS_TYPES = {"Corner": "corner", "Free Kick": "free_kick", "Throw-in": "throw_in",
                      "Goal Kick": "goal_kick", "Kick Off": "kick_off"}
RESTART_SHOT_TYPES = {"Penalty": "penalty", "Free Kick": "free_kick", "Corner": "corner", "Kick Off": "kick_off"}
RESTART_TYPES = ("corner", "free_kick", "throw_in", "goal_kick", "kick_off", "penalty")
OPEN_PLAY_PATTERNS = frozenset({"Regular Play", "From Counter", "From Keeper"})
# play_pattern -> origin it implies (None = no specific restart implied)
PATTERN_ORIGIN = {"From Corner": "corner", "From Free Kick": "free_kick", "From Throw In": "throw_in",
                  "From Goal Kick": "goal_kick", "From Kick Off": "kick_off", "Regular Play": "open_play",
                  "From Counter": "open_play", "From Keeper": "open_play", "Other": None}
ORIGINS = ("open_play", *RESTART_TYPES, "drop_ball", "restart_unconfirmed", "other")
ANALYSIS_GROUPS = ("open_play", "restart_origin", "excluded_other")


def restart_action(event_type: pd.Series, pass_type: pd.Series, shot_type: pd.Series) -> pd.Series:
    """Restart type of each event (``corner``, ``free_kick`` ...) or None."""
    from_pass = pass_type.map(RESTART_PASS_TYPES).where(event_type == "Pass")
    from_shot = shot_type.map(RESTART_SHOT_TYPES).where(event_type == "Shot")
    out = from_pass.fillna(from_shot)
    return out.astype(object).where(out.notna(), None)


def classify_origin(start_restart: pd.Series, play_pattern: pd.Series, start_event_type: pd.Series) -> pd.Series:
    """Origin of each possession (rule 2 above)."""
    restart = start_restart.astype(object)
    out = pd.Series("other", index=restart.index, dtype=object)
    out[play_pattern.isin(OPEN_PLAY_PATTERNS)] = "open_play"
    named_restart = play_pattern.map(PATTERN_ORIGIN).isin(RESTART_TYPES)
    out[named_restart] = "restart_unconfirmed"
    out[start_event_type == "Referee Ball-Drop"] = "drop_ball"
    has_restart = restart.notna()
    out[has_restart] = restart[has_restart]
    return out


def origin_pattern_conflict(origin: pd.Series, play_pattern: pd.Series) -> pd.Series:
    """True where play_pattern implies a different origin (pattern "Other" implies nothing)."""
    implied = play_pattern.map(PATTERN_ORIGIN)
    return implied.notna() & (implied != origin)


def analysis_group(origin: pd.Series, n_restart_actions: pd.Series) -> pd.Series:
    """Mutually exclusive analysis group (rule 4 above)."""
    out = pd.Series("excluded_other", index=origin.index, dtype=object)
    out[origin.isin(RESTART_TYPES)] = "restart_origin"
    out[(origin == "open_play") & (n_restart_actions == 0)] = "open_play"
    return out


def add_context(possessions: pd.DataFrame) -> pd.DataFrame:
    """Add ``analysis_group`` to a possession table that has ``origin`` and ``n_restart_actions``."""
    missing = {"origin", "n_restart_actions"} - set(possessions.columns)
    if missing:
        raise KeyError(f"possession table lacks {sorted(missing)}: rerun the season pipeline (>= v2.7)")
    return possessions.assign(analysis_group=analysis_group(possessions["origin"], possessions["n_restart_actions"]))


def classification_summary(possessions: pd.DataFrame) -> pd.DataFrame:
    """Counts and shares per origin, with the analysis group each origin feeds."""
    p = add_context(possessions)
    t = (p.groupby(["analysis_group", "origin"]).size().rename("possessions").reset_index())
    t["share"] = t["possessions"] / len(p)
    t["conflicts_with_play_pattern"] = t.apply(
        lambda r: int(p.loc[(p["origin"] == r["origin"]) & (p["analysis_group"] == r["analysis_group"]),
                            "origin_pattern_conflict"].sum()), axis=1)
    order = {g: i for i, g in enumerate(ANALYSIS_GROUPS)}
    return t.sort_values(["analysis_group", "possessions"], key=lambda s: s.map(order) if s.name == "analysis_group"
                         else -s).reset_index(drop=True)


def counts_by(possessions: pd.DataFrame, by: str) -> pd.DataFrame:
    """Possessions per team or match and analysis group, with the open-play share."""
    p = add_context(possessions)
    t = pd.crosstab(p[by], p["analysis_group"]).reindex(columns=list(ANALYSIS_GROUPS), fill_value=0)
    t["total"] = t.sum(axis=1)
    t["open_play_share"] = t["open_play"] / t["total"]
    return t


def restart_continuation(possessions: pd.DataFrame) -> pd.DataFrame:
    """How far restart-origin possessions go beyond the restart itself (they can turn into open play):
    share with at least 2 and at least 5 own pass attempts, per origin."""
    p = add_context(possessions)
    r = p[p["analysis_group"] == "restart_origin"]
    return r.groupby("origin").agg(possessions=("n_passes", "size"),
                                   share_2plus_passes=("n_passes", lambda s: float(np.mean(s >= 2))),
                                   share_5plus_passes=("n_passes", lambda s: float(np.mean(s >= 5))),
                                   median_passes=("n_passes", "median"))
