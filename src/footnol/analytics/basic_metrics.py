"""First team and player metrics from StatsBomb events.

Definitions (all follow the StatsBomb Open Data *Events v4.0.0* spec)
--------------------------------------------------------------------
* **Pass attempt**: every ``Pass`` event, including set pieces (corners,
  free kicks, throw-ins, goal kicks, kick-offs) unless ``open_play_only=True``.
* **Completed pass**: a ``Pass`` with **no** ``pass.outcome``. StatsBomb only
  writes an outcome when the pass fails: ``Incomplete``, ``Out``,
  ``Pass Offside``, ``Unknown`` or ``Injury Clearance``.
* **Shot**: every ``Shot`` event in periods 1-4. Period 5 (penalty shootout)
  is excluded from every match total, because shootout kicks are not match goals.
* **Shot on target**: outcome ``Goal``, ``Saved`` or ``Saved To Post``.
  ``Saved Off T`` (saved, but would have missed) and ``Post`` are *not* on target.
* **Goals (team)**: shots with outcome ``Goal`` + ``Own Goal For`` events
  (StatsBomb attributes ``Own Goal For`` to the team that benefits).
* **Goals (player)**: the player's shots with outcome ``Goal``; own goals are
  not credited to anyone's scoring tally.
* **Assist**: a pass flagged ``pass.goal_assist``. **Key pass**: a pass flagged
  ``pass.shot_assist`` (assisted a shot that did *not* score). Chances created =
  key passes + assists. Only passes can be assists in this data.
* **xG**: StatsBomb's ``shot.statsbomb_xg`` (the provider's model, not ours).
  ``npxg`` excludes penalties.

Possession is estimated two ways; neither is an official statistic (see
:func:`possession_share_by_passes` and :func:`possession_share_by_time`).
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from footnol.data.loader import as_list

SHOT_ON_TARGET_OUTCOMES = frozenset({"Goal", "Saved", "Saved To Post"})
PENALTY_SHOOTOUT_PERIOD = 5
MATCH_PERIODS = (1, 2, 3, 4)
SET_PIECE_PASS_TYPES = frozenset({"Corner", "Free Kick", "Goal Kick", "Kick Off", "Throw-in"})
SENDING_OFF_CARDS = frozenset({"Red Card", "Second Yellow"})


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #
def match_events(events: pd.DataFrame) -> pd.DataFrame:
    """Events from regular and extra time only (drops the penalty shootout)."""
    return events[events["period"].isin(MATCH_PERIODS)]


def pass_events(events: pd.DataFrame, open_play_only: bool = False) -> pd.DataFrame:
    passes = match_events(events)
    passes = passes[passes["event_type"] == "Pass"]
    if open_play_only:
        passes = passes[~passes["pass_type"].isin(SET_PIECE_PASS_TYPES)]
    return passes


def is_completed_pass(events: pd.DataFrame) -> pd.Series:
    """Boolean mask: ``Pass`` events without an outcome (StatsBomb's 'complete')."""
    return (events["event_type"] == "Pass") & events["pass_outcome"].isna()


def shot_events(events: pd.DataFrame) -> pd.DataFrame:
    shots = match_events(events)
    return shots[shots["event_type"] == "Shot"]


def is_on_target(shots: pd.DataFrame) -> pd.Series:
    return shots["shot_outcome"].isin(SHOT_ON_TARGET_OUTCOMES)


def period_clock(events: pd.DataFrame) -> pd.Series:
    """Seconds within the period, forced to be non-decreasing in event order.

    StatsBomb timestamps occasionally jump backwards (e.g. match 3754305 has a
    first-half event stamped 00:00:00.198 between events at 47:56 and 47:58).
    Sorting by ``index`` and taking the running maximum per period removes such
    glitches without dropping the event. Returned in the original row order.
    """
    ordered = events.sort_values(["period", "index"])
    clock = ordered.groupby("period")["time_seconds"].cummax()
    return clock.reindex(events.index)


def count_clock_anomalies(events: pd.DataFrame) -> int:
    """Number of events whose timestamp is earlier than an earlier-indexed event in the same period."""
    return int((period_clock(events) > events["time_seconds"] + 1e-9).sum())


def _pct(numerator: pd.Series | float, denominator: pd.Series | float):
    """Percentage that stays NaN (not 0 or inf) when the denominator is 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        result = 100.0 * np.asarray(numerator, dtype=float) / np.asarray(denominator, dtype=float)
    result = np.where(np.asarray(denominator, dtype=float) == 0, np.nan, result)
    if isinstance(numerator, pd.Series):
        return pd.Series(result, index=numerator.index)
    return float(result)


def _teams(events: pd.DataFrame) -> list[str]:
    return sorted(events["team"].dropna().unique())


# --------------------------------------------------------------------------- #
# Possession estimates
# --------------------------------------------------------------------------- #
def possession_share_by_passes(events: pd.DataFrame) -> pd.Series:
    """Possession % estimated as each team's share of all pass attempts.

    A common broadcast-style proxy: cheap and robust, but it rewards short
    passing (ten 5 m passes weigh ten times more than one 50 m pass) and says
    nothing about time on the ball.
    """
    counts = pass_events(events).groupby("team").size().reindex(_teams(events), fill_value=0)
    return _pct(counts, counts.sum()).rename("possession_pass_share")


def possession_share_by_time(events: pd.DataFrame) -> pd.Series:
    """Possession % estimated from the duration of StatsBomb possession chains.

    Method, per period: each ``possession`` id lasts from its first event to the
    first event of the next possession (the last one runs to the period's final
    event, ``Half End``). Its duration is credited to ``possession_team``.

    Limitations: dead-ball time (ball out, fouls, injuries, celebrations) is
    credited to the team that had the last possession, because events do not
    mark when the ball is out of play. StatsBomb possessions can also include
    brief opposition touches. Treat it as an estimate, not official possession.
    """
    totals: dict[str, float] = {}
    ev = match_events(events).assign(clock=period_clock(events)).sort_values(["period", "index"])
    for _, period_events in ev.groupby("period"):
        # chain order and start time come from the first event *by index*, on a monotonic clock
        chains = period_events.groupby("possession", sort=False).agg(
            start=("clock", "first"), team=("possession_team", "first"))
        period_end = period_events["clock"].max()
        durations = (chains["start"].shift(-1).fillna(period_end) - chains["start"]).clip(lower=0)
        for team, seconds in durations.groupby(chains["team"]).sum().items():
            totals[team] = totals.get(team, 0.0) + float(seconds)
    series = pd.Series(totals, dtype=float).reindex(_teams(events), fill_value=0.0)
    return _pct(series, series.sum()).rename("possession_time_share")


# --------------------------------------------------------------------------- #
# Minutes played (derived from events, not lineup spells; see the loader)
# --------------------------------------------------------------------------- #
def _period_lengths(events: pd.DataFrame) -> dict[int, float]:
    ev = match_events(events)
    return period_clock(ev).groupby(ev["period"]).max().astype(float).to_dict()


def player_minutes(events: pd.DataFrame) -> pd.DataFrame:
    """Approximate minutes on the pitch per player, from events.

    On: ``Starting XI`` (kick-off) or entering as a ``Substitution`` replacement.
    Off: substituted, a ``Red Card``/``Second Yellow``, a permanent ``Player Off``,
    or the final event of the match. Time in each period is measured with the
    period clock (``time_seconds``), so first-half stoppage time is counted.
    """
    periods = _period_lengths(events)
    if not periods:
        return pd.DataFrame(columns=["team", "player_id", "player", "on", "off", "minutes"])
    last_period = max(periods)
    spells: dict[int, dict] = {}

    for row in events[events["event_type"] == "Starting XI"].itertuples():
        for p in as_list(row.tactics_lineup):
            spells[p["player_id"]] = {"team": row.team, "player": p["player"], "on": (1, 0.0), "off": None}

    ev = match_events(events)
    ev = ev.assign(clock=period_clock(ev)).sort_values(["period", "index"])
    for row in ev.itertuples():
        moment = (int(row.period), float(row.clock))
        if row.event_type == "Substitution":
            if pd.notna(row.player_id) and int(row.player_id) in spells:
                spells[int(row.player_id)]["off"] = moment
            if pd.notna(row.substitution_replacement_id):
                spells[int(row.substitution_replacement_id)] = {
                    "team": row.team, "player": row.substitution_replacement, "on": moment, "off": None,
                }
        elif row.card in SENDING_OFF_CARDS or (row.event_type == "Player Off" and row.player_off_permanent):
            if pd.notna(row.player_id) and int(row.player_id) in spells and spells[int(row.player_id)]["off"] is None:
                spells[int(row.player_id)]["off"] = moment

    rows = []
    for player_id, s in spells.items():
        off = s["off"] or (last_period, periods[last_period])
        seconds = 0.0
        for period, length in periods.items():
            if period < s["on"][0] or period > off[0]:
                continue
            start = s["on"][1] if period == s["on"][0] else 0.0
            end = off[1] if period == off[0] else length
            seconds += max(0.0, end - start)
        rows.append({"team": s["team"], "player_id": player_id, "player": s["player"],
                     "on": s["on"], "off": s["off"], "minutes": round(seconds / 60.0, 1)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Summaries
# --------------------------------------------------------------------------- #
def team_match_summary(events: pd.DataFrame, open_play_only: bool = False) -> pd.DataFrame:
    """One row per team for a single match. See module docstring for definitions."""
    teams = _teams(events)
    passes = pass_events(events, open_play_only=open_play_only)
    shots = shot_events(events)
    own_goals_for = match_events(events)
    own_goals_for = own_goals_for[own_goals_for["event_type"] == "Own Goal For"]

    out = pd.DataFrame(index=pd.Index(teams, name="team"))
    out["passes"] = passes.groupby("team").size()
    out["passes_completed"] = passes[is_completed_pass(passes)].groupby("team").size()
    out["shots"] = shots.groupby("team").size()
    out["shots_on_target"] = shots[is_on_target(shots)].groupby("team").size()
    out["shot_goals"] = shots[shots["shot_outcome"] == "Goal"].groupby("team").size()
    out["own_goals_for"] = own_goals_for.groupby("team").size()
    out = out.fillna(0).astype(int)
    out["goals"] = out["shot_goals"] + out["own_goals_for"]
    out["pass_completion_pct"] = _pct(out["passes_completed"], out["passes"]).round(1)
    out["xg"] = shots.groupby("team")["shot_xg"].sum().reindex(teams).fillna(0).round(2)
    npxg = shots[shots["shot_type"] != "Penalty"].groupby("team")["shot_xg"].sum()
    out["npxg"] = npxg.reindex(teams).fillna(0).round(2)
    out["possession_pass_share"] = possession_share_by_passes(events).round(1)
    out["possession_time_share"] = possession_share_by_time(events).round(1)
    out.insert(0, "match_id", events["match_id"].iloc[0] if len(events) else pd.NA)
    return out


def player_match_summary(events: pd.DataFrame) -> pd.DataFrame:
    """One row per player who appeared (or recorded an event) in a single match."""
    passes = pass_events(events)
    shots = shot_events(events)
    g = lambda df: df.groupby(["team", "player_id"]).size()  # noqa: E731

    minutes = player_minutes(events)
    idx_frames = [match_events(events).dropna(subset=["player_id"])[["team", "player_id"]]]
    if not minutes.empty:
        idx_frames.append(minutes[["team", "player_id"]])
    index = pd.MultiIndex.from_frame(pd.concat(idx_frames).drop_duplicates().astype({"player_id": "int64"}))
    out = pd.DataFrame(index=index)
    out["passes"] = g(passes)
    out["passes_completed"] = g(passes[is_completed_pass(passes)])
    out["shots"] = g(shots)
    out["shots_on_target"] = g(shots[is_on_target(shots)])
    out["goals"] = g(shots[shots["shot_outcome"] == "Goal"])
    out["assists"] = g(passes[passes["pass_goal_assist"]])
    out["key_passes"] = g(passes[passes["pass_shot_assist"]])
    out = out.fillna(0).astype(int)
    out["chances_created"] = out["key_passes"] + out["assists"]
    out["xg"] = shots.groupby(["team", "player_id"])["shot_xg"].sum().reindex(out.index).fillna(0).round(2)
    out["pass_completion_pct"] = _pct(out["passes_completed"], out["passes"]).round(1)

    names = events.dropna(subset=["player_id"]).groupby("player_id")["player"].first()
    positions = (
        events.dropna(subset=["player_id", "position"])
        .groupby("player_id")["position"].agg(lambda s: s.value_counts().index[0])
    )
    out = out.reset_index()
    out["player"] = out["player_id"].map(names)
    out["main_position"] = out["player_id"].map(positions)
    if not minutes.empty:
        mins = minutes.set_index("player_id")["minutes"]
        out["minutes"] = out["player_id"].map(mins)
        missing = out["player"].isna()
        out.loc[missing, "player"] = out.loc[missing, "player_id"].map(minutes.set_index("player_id")["player"])
    else:
        out["minutes"] = np.nan
    out.insert(0, "match_id", events["match_id"].iloc[0] if len(events) else pd.NA)
    first = ["match_id", "team", "player_id", "player", "main_position", "minutes"]
    return out[first + [c for c in out.columns if c not in first]].sort_values(
        ["team", "minutes", "passes"], ascending=[True, False, False]
    ).reset_index(drop=True)


def aggregate_player_summaries(summaries: Iterable[pd.DataFrame]) -> pd.DataFrame:
    """Sum per-match player rows into multi-match totals (percentages recomputed)."""
    df = pd.concat(list(summaries), ignore_index=True)
    counts = ["minutes", "passes", "passes_completed", "shots", "shots_on_target", "goals",
              "assists", "key_passes", "chances_created", "xg"]
    agg = df.groupby(["team", "player_id"]).agg(
        player=("player", "first"), matches=("match_id", "nunique"), **{c: (c, "sum") for c in counts}
    )
    agg["pass_completion_pct"] = _pct(agg["passes_completed"], agg["passes"]).round(1)
    agg["xg"] = agg["xg"].round(2)
    return agg.reset_index().sort_values(["team", "minutes"], ascending=[True, False]).reset_index(drop=True)


def reconcile_goals(team_summary: pd.DataFrame, match: pd.Series | dict) -> dict[str, tuple[int, int]]:
    """Compare event-derived goals with the official score in match metadata.

    Returns ``{team: (goals_from_events, goals_in_metadata)}`` and raises
    ``ValueError`` on any mismatch. A mismatch means our event definitions are
    wrong or the data is inconsistent, and it must not be ignored.
    """
    expected = {match["home_team"]: int(match["home_score"]), match["away_team"]: int(match["away_score"])}
    result = {team: (int(team_summary.loc[team, "goals"]) if team in team_summary.index else 0, score)
              for team, score in expected.items()}
    mismatches = {t: v for t, v in result.items() if v[0] != v[1]}
    if mismatches:
        raise ValueError(f"goal mismatch for match {match.get('match_id')}: {mismatches}")
    return result
