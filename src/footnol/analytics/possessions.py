"""Possession-sequence extraction: one row per StatsBomb possession chain.

This table is the foundation for tactical pattern discovery: each row describes
*where* a possession started and ended, *how* the ball travelled, *who* was
involved and *how it finished*.

Source of truth: StatsBomb's own ``possession`` id
-------------------------------------------------
StatsBomb assigns every event a sequential ``possession`` id and a
``possession_team``. We use these ids instead of inferring possessions from
changes of team, because (verified on Day 2 data):

* consecutive possessions often belong to the **same team** (~1 in 3): a new
  possession starts after a restart (throw-in, free kick) even if the team keeps
  the ball, so "team changed" is *not* "possession changed";
* 17-22% of the events inside a possession are the **opponent's** (pressures,
  duels, blocks): the chain is defined by who controls the ball, not by who
  acts.

Edge cases handled (all documented in docs/POSSESSIONS.md):

1. **Administrative possession.** Possession 1 typically holds only
   ``Starting XI``/``Half Start`` events. Chains with no on-ball event of the
   possession team are excluded from the table and counted in the report.
2. **Half-time.** Second-half administrative events (``Half Start``,
   substitutions at 00:00) inherit the last first-half possession id. Only
   non-administrative events are used, so the chain stays in one period.
3. **Clock glitches.** Timestamps are made monotonic per period
   (:func:`period_clock`) before computing durations.
4. **Penalty shootout** (period 5) is excluded.

Coordinates are StatsBomb's (120 x 80, possession team attacking left to right,
y = 0 is that team's left), so every possession is already oriented the same way.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from footnol.analytics.basic_metrics import match_events, period_clock

ADMIN_EVENT_TYPES = frozenset({
    "Starting XI", "Half Start", "Half End", "Substitution", "Tactical Shift",
    "Player On", "Player Off", "Injury Stoppage", "Bad Behaviour", "Camera On", "Camera off",
})
SET_PIECE_PATTERNS = frozenset({"From Corner", "From Free Kick", "From Throw In", "From Goal Kick",
                                "From Kick Off", "From Keeper"})
BALL_OUT_PATTERNS = frozenset({"From Throw In", "From Goal Kick", "From Corner"})

# Zones: thirds along x (own goal -> opponent goal) x channels along y (team's left -> right).
X_EDGES = (40.0, 80.0)
Y_EDGES = (80.0 / 3, 160.0 / 3)
THIRDS = ("defensive_third", "middle_third", "final_third")
CHANNELS = ("left", "centre", "right")

POSSESSION_COLUMNS = [
    "match_id", "possession", "team", "period", "play_pattern", "start_event_type",
    "start_time", "end_time", "start_clock_s", "end_clock_s", "duration_s",
    "start_x", "start_y", "end_x", "end_y", "start_zone", "end_zone",
    "max_x", "min_y", "max_y", "width_y", "net_progression_x",
    "n_events", "n_events_total", "n_passes", "n_completed_passes", "n_forward_passes",
    "n_completed_forward_passes", "n_carries", "n_dribbles", "n_shots", "n_players",
    "xg", "has_shot", "has_goal", "reached_final_third", "is_counter", "is_set_piece",
    "next_possession_team", "next_play_pattern", "end_reason", "outcome",
]


def zone(x: float, y: float) -> str | None:
    """Name of the 3x3 zone (third + channel) containing (x, y); None if unknown."""
    if pd.isna(x) or pd.isna(y):
        return None
    third = THIRDS[int(np.searchsorted(X_EDGES, x, side="right"))]
    channel = CHANNELS[int(np.searchsorted(Y_EDGES, y, side="right"))]
    return f"{third}_{channel}"


def _end_point(last: pd.Series) -> tuple[float, float]:
    """Where the ball was at the end of the team's last action."""
    if last["event_type"] == "Pass" and pd.isna(last["pass_outcome"]) and pd.notna(last["pass_end_x"]):
        return last["pass_end_x"], last["pass_end_y"]
    if last["event_type"] == "Carry" and pd.notna(last["carry_end_x"]):
        return last["carry_end_x"], last["carry_end_y"]
    return last["location_x"], last["location_y"]


def _path_points(own: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """All ball positions the team produced: event locations, completed-pass ends, carry ends."""
    completed = own[(own["event_type"] == "Pass") & own["pass_outcome"].isna()]
    carries = own[own["event_type"] == "Carry"]
    xs = np.concatenate([own["location_x"].to_numpy(float), completed["pass_end_x"].to_numpy(float),
                         carries["carry_end_x"].to_numpy(float)])
    ys = np.concatenate([own["location_y"].to_numpy(float), completed["pass_end_y"].to_numpy(float),
                         carries["carry_end_y"].to_numpy(float)])
    keep = ~(np.isnan(xs) | np.isnan(ys))
    return xs[keep], ys[keep]


def _end_reason(has_goal: bool, has_shot: bool, team: str, next_team, next_pattern) -> str:
    """Why the possession ended, from the possession itself and the next one.

    goal > shot > (what happened next): ``period_end`` (no next possession in
    the period), ``retained_restart`` (same team again, e.g. throw-in after a
    deflection), ``ball_out`` (opponent restarts with throw-in/goal kick/corner),
    ``foul_or_offside`` (opponent free kick), ``turnover`` (opponent wins it in play).
    """
    if has_goal:
        return "goal"
    if has_shot:
        return "shot"
    if next_team is None:
        return "period_end"
    if next_team == team:
        return "retained_restart"
    if next_pattern in BALL_OUT_PATTERNS:
        return "ball_out"
    if next_pattern == "From Free Kick":
        return "foul_or_offside"
    return "turnover"


def extract_possessions(events: pd.DataFrame) -> pd.DataFrame:
    """One row per playable possession chain of a single match (see module docstring)."""
    ev = match_events(events)
    ev = ev.assign(clock=period_clock(ev)).sort_values(["period", "index"])
    play = ev[~ev["event_type"].isin(ADMIN_EVENT_TYPES)]

    rows = []
    chains = list(play.groupby("possession", sort=False))
    for i, (pid, chain) in enumerate(chains):
        team = chain["possession_team"].iloc[0]
        own = chain[(chain["team"] == team) & chain["location_x"].notna()]
        if own.empty:
            continue  # administrative / no on-ball action by the possession team
        period = int(own["period"].iloc[0])
        chain = chain[chain["period"] == period]
        own = own[own["period"] == period]
        first, last = own.iloc[0], own.iloc[-1]
        end_x, end_y = _end_point(last)
        xs, ys = _path_points(own)

        passes = own[own["event_type"] == "Pass"]
        completed = passes["pass_outcome"].isna()
        forward = (passes["pass_end_x"] - passes["location_x"]) > 0
        shots = own[own["event_type"] == "Shot"]
        own_goals = chain[(chain["event_type"] == "Own Goal For") & (chain["team"] == team)]
        has_goal = bool((shots["shot_outcome"] == "Goal").any() or len(own_goals))

        nxt = chains[i + 1][1] if i + 1 < len(chains) else None
        if nxt is not None and int(nxt["period"].iloc[0]) != period:
            nxt = None  # the next possession belongs to another period
        next_team = nxt["possession_team"].iloc[0] if nxt is not None else None
        next_pattern = nxt["play_pattern"].iloc[0] if nxt is not None else None
        reason = _end_reason(has_goal, len(shots) > 0, team, next_team, next_pattern)
        pattern = chain["play_pattern"].iloc[0]

        rows.append({
            "match_id": first["match_id"],
            "possession": int(pid),
            "team": team,
            "period": period,
            "play_pattern": pattern,
            "start_event_type": first["event_type"],
            "start_time": first["timestamp"],
            "end_time": last["timestamp"],
            "start_clock_s": float(chain["clock"].iloc[0]),
            "end_clock_s": float(chain["clock"].iloc[-1]),
            "duration_s": float(chain["clock"].iloc[-1] - chain["clock"].iloc[0]),
            "start_x": first["location_x"], "start_y": first["location_y"],
            "end_x": end_x, "end_y": end_y,
            "start_zone": zone(first["location_x"], first["location_y"]),
            "end_zone": zone(end_x, end_y),
            "max_x": float(xs.max()), "min_y": float(ys.min()), "max_y": float(ys.max()),
            "width_y": float(ys.max() - ys.min()),
            "net_progression_x": float(end_x - first["location_x"]),
            "n_events": len(own),
            "n_events_total": len(chain),
            "n_passes": len(passes),
            "n_completed_passes": int(completed.sum()),
            "n_forward_passes": int(forward.sum()),
            "n_completed_forward_passes": int((forward & completed).sum()),
            "n_carries": int((own["event_type"] == "Carry").sum()),
            "n_dribbles": int((own["event_type"] == "Dribble").sum()),
            "n_shots": len(shots),
            "n_players": int(own["player_id"].nunique()),
            "xg": float(shots["shot_xg"].sum()) if len(shots) else 0.0,
            "has_shot": len(shots) > 0,
            "has_goal": has_goal,
            "reached_final_third": bool(xs.max() >= X_EDGES[1]),
            "is_counter": pattern == "From Counter",
            "is_set_piece": pattern in SET_PIECE_PATTERNS,
            "next_possession_team": next_team,
            "next_play_pattern": next_pattern,
            "end_reason": reason,
            "outcome": "goal" if has_goal else ("shot" if len(shots) else "no_shot"),
        })
    return pd.DataFrame(rows, columns=POSSESSION_COLUMNS)


def possession_report(events: pd.DataFrame, possessions: pd.DataFrame) -> dict:
    """Coverage numbers that make the extraction auditable."""
    ev = match_events(events)
    all_ids = set(ev["possession"].dropna().astype(int))
    kept = set(possessions["possession"])
    spans = ev.groupby("possession")["period"].nunique()
    own_chain_passes = possessions.groupby("team")["n_passes"].sum()
    all_passes = ev[ev["event_type"] == "Pass"].groupby("team").size()
    return {
        "possession_ids": len(all_ids),
        # Passes by the team *without* possession (mostly one-touch recovery passes made
        # before control was established, which StatsBomb keeps in the opponent's chain).
        "passes_outside_own_possessions": (all_passes - own_chain_passes.reindex(all_passes.index, fill_value=0))
        .astype(int).to_dict(),
        "extracted": len(kept),
        "excluded_without_on_ball_action": sorted(all_ids - kept),
        "ids_spanning_periods": int((spans > 1).sum()),
        "same_team_consecutive": int((possessions["team"] == possessions["team"].shift()).sum()),
        "opponent_event_share": round(float((ev["team"] != ev["possession_team"]).mean()), 3),
    }
