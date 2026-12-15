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
from footnol.analytics.open_play import classify_origin, origin_pattern_conflict, restart_action

ADMIN_EVENT_TYPES = frozenset({
    "Starting XI", "Half Start", "Half End", "Substitution", "Tactical Shift",
    "Player On", "Player Off", "Injury Stoppage", "Bad Behaviour", "Camera On", "Camera off",
})
# Restarts after a stoppage. "From Keeper" (goalkeeper distribution in open play) is NOT a restart.
RESTART_PATTERNS = frozenset({"From Corner", "From Free Kick", "From Throw In", "From Goal Kick", "From Kick Off"})
BALL_OUT_PATTERNS = frozenset({"From Throw In", "From Goal Kick", "From Corner"})

# Zones: thirds along x (own goal -> opponent goal) x channels along y (team's left -> right).
X_EDGES = (40.0, 80.0)
Y_EDGES = (80.0 / 3, 160.0 / 3)
THIRDS = ("defensive_third", "middle_third", "attacking_third")
CHANNELS = ("left", "centre", "right")

POSSESSION_COLUMNS = [
    "match_id", "possession", "team", "period", "start_index", "play_pattern", "start_event_type", "start_restart_type",
    "n_restart_actions", "origin", "origin_pattern_conflict",
    "start_time", "end_time", "start_clock_s", "end_clock_s", "duration_s",
    "start_x", "start_y", "end_x", "end_y", "start_zone", "end_zone",
    "max_x", "min_y", "max_y", "width_y", "net_progression_x",
    "n_events", "n_events_total", "n_passes", "n_completed_passes", "n_forward_passes",
    "n_completed_forward_passes", "n_carries", "n_dribbles", "n_shots", "n_players",
    "xg", "has_shot", "n_goals", "has_goal", "n_opponent_shots", "opponent_xg", "n_opponent_goals", "opponent_goal",
    "forward_distance", "backward_distance", "path_length", "path_net_progression", "lateral_distance", "n_final_third_entries", "central_share", "mean_pass_length",
    "n_long_passes", "reached_attacking_third", "is_counter", "from_restart",
    "next_possession_team", "next_play_pattern", "end_reason", "outcome",
]


# Long pass: >= 35 yards (StatsBomb units are yards; 35 yd = 32 m, the usual long-ball cut-off).
LONG_PASS_YARDS = 35.0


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


END_REASON_TO_OUTCOME = {
    "goal": "goal",
    "shot_no_goal": "shot_no_goal",
    "turnover": "turnover",
    "out_of_play": "out_of_play",
    "out_of_play_retained": "out_of_play",
    "period_end": "end_of_period",
    "foul_won": "other",
    "foul_or_offside_conceded": "other",
    "retained_other": "other",
    "other": "other",
}
# "shot_no_goal": the possession team shot but did not score (goal has priority), so the
# label is not a shot rate; use ``has_shot`` for "possession with a shot".
OUTCOMES = ("goal", "shot_no_goal", "turnover", "out_of_play", "end_of_period", "other")


def _end_reason(has_goal: bool, has_shot: bool, team: str, next_team, next_pattern) -> str:
    """Why the possession ended, inferred from the possession and the *next* one.

    Priority: ``goal`` > ``shot_no_goal`` > what the next possession in the same period
    shows. None of these labels is recorded by StatsBomb directly; they are
    inferred from the next chain's team and play pattern:

    * no next possession in the period -> ``period_end``
    * same team next: restart from throw-in/goal kick/corner -> ``out_of_play_retained``;
      from a free kick -> ``foul_won``; anything else -> ``retained_other``
    * opponent next: throw-in/goal kick/corner -> ``out_of_play``; free kick ->
      ``foul_or_offside_conceded``; open play (Regular Play, From Counter, From Keeper)
      -> ``turnover``; anything else (e.g. "Other", kick-off) -> ``other``
    """
    if has_goal:
        return "goal"
    if has_shot:
        return "shot_no_goal"
    if next_team is None:
        return "period_end"
    if next_team == team:
        if next_pattern in BALL_OUT_PATTERNS:
            return "out_of_play_retained"
        if next_pattern == "From Free Kick":
            return "foul_won"
        return "retained_other"
    if next_pattern in BALL_OUT_PATTERNS:
        return "out_of_play"
    if next_pattern == "From Free Kick":
        return "foul_or_offside_conceded"
    if next_pattern in ("Regular Play", "From Counter", "From Keeper"):
        return "turnover"
    return "other"


def _require_single_match(events: pd.DataFrame, caller: str) -> None:
    """Possession ids are per match; refuse input that mixes matches."""
    if "match_id" not in events.columns:
        raise ValueError(f"{caller}: events have no match_id column")
    if events.empty:
        return
    ids = events["match_id"]
    if ids.isna().any() or ids.nunique() > 1:
        shown = sorted(int(i) for i in ids.dropna().unique())[:5]
        raise ValueError(f"{caller}: expected events of exactly one match, got match_id values {shown}"
                         f"{' plus missing ids' if ids.isna().any() else ''}")


def extract_possessions(events: pd.DataFrame) -> pd.DataFrame:
    """One row per playable possession chain of a single match (see module docstring).

    Vectorised with group-wise operations (~20x faster than a per-chain loop);
    ``tests/test_possessions.py`` pins the behaviour on a hand-built match.
    Raises ``ValueError`` if ``events`` holds more than one match: possession ids
    restart at 1 in every match, so mixing matches would merge unrelated chains.
    """
    _require_single_match(events, "extract_possessions")
    ev = match_events(events)
    ev = ev.assign(clock=period_clock(ev)).sort_values(["period", "index"])
    play = ev[~ev["event_type"].isin(ADMIN_EVENT_TYPES)]
    if play.empty:
        return pd.DataFrame(columns=POSSESSION_COLUMNS)

    # Chain order, team and first-event period for *every* playable chain (needed for "next possession").
    chains = play.groupby("possession", sort=False).agg(
        team=("possession_team", "first"), first_period=("period", "first"), play_pattern=("play_pattern", "first"))
    chains["next_team"] = chains["team"].shift(-1)
    chains["next_pattern"] = chains["play_pattern"].shift(-1)
    chains["next_period"] = chains["first_period"].shift(-1)

    own_all = play[(play["team"] == play["possession_team"]) & play["location_x"].notna()]
    chain_period = own_all.groupby("possession")["period"].first()
    keep = chains.index.intersection(chain_period.index)  # chains with an on-ball action by the possession team
    if keep.empty:
        return pd.DataFrame(columns=POSSESSION_COLUMNS)
    in_period = play["period"].to_numpy() == play["possession"].map(chain_period).to_numpy()
    chain_ev = play[in_period]
    own = own_all[own_all["period"].to_numpy() == own_all["possession"].map(chain_period).to_numpy()]

    g_chain, g_own = chain_ev.groupby("possession"), own.groupby("possession")
    first = g_own.head(1).set_index("possession")
    last = g_own.tail(1).set_index("possession")

    # End point of the last own action.
    completed_last = (last["event_type"] == "Pass") & last["pass_outcome"].isna() & last["pass_end_x"].notna()
    carry_last = (last["event_type"] == "Carry") & last["carry_end_x"].notna()
    end_x = last["location_x"].where(~completed_last, last["pass_end_x"]).where(~carry_last, last["carry_end_x"])
    end_y = last["location_y"].where(~completed_last, last["pass_end_y"]).where(~carry_last, last["carry_end_y"])

    # Ball path: own locations + completed-pass ends + carry ends.
    is_pass = own["event_type"] == "Pass"
    completed = is_pass & own["pass_outcome"].isna()
    carries = own["event_type"] == "Carry"
    path = pd.concat([
        own[["possession", "location_x", "location_y"]].set_axis(["possession", "x", "y"], axis=1),
        own.loc[completed, ["possession", "pass_end_x", "pass_end_y"]].set_axis(["possession", "x", "y"], axis=1),
        own.loc[carries, ["possession", "carry_end_x", "carry_end_y"]].set_axis(["possession", "x", "y"], axis=1),
    ]).dropna()
    g_path = path.groupby("possession")

    # Ordered ball path (start of each own action, then its end if the ball got there):
    # forward / lateral distance travelled, final-third entries.
    ordered = pd.concat([
        own[["possession", "index", "location_x", "location_y"]].set_axis(["possession", "index", "x", "y"], axis=1)
        .assign(_step=0),
        own.loc[completed, ["possession", "index", "pass_end_x", "pass_end_y"]]
        .set_axis(["possession", "index", "x", "y"], axis=1).assign(_step=1),
        own.loc[carries, ["possession", "index", "carry_end_x", "carry_end_y"]]
        .set_axis(["possession", "index", "x", "y"], axis=1).assign(_step=1),
    ]).dropna(subset=["x", "y"]).sort_values(["possession", "index", "_step"], kind="stable")
    step_dx = ordered.groupby("possession")["x"].diff()
    step_dy = ordered.groupby("possession")["y"].diff()
    prev_x = ordered.groupby("possession")["x"].shift()
    entry = (prev_x < X_EDGES[1]) & (ordered["x"] >= X_EDGES[1])
    path_sums = pd.DataFrame({"possession": ordered["possession"], "_fwd": step_dx.clip(lower=0).fillna(0.0),
                              "_bwd": (-step_dx).clip(lower=0).fillna(0.0),
                              "_len": np.hypot(step_dx.fillna(0.0), step_dy.fillna(0.0)),
                              "_lat": step_dy.abs().fillna(0.0), "_entry": entry.astype(int)}
                             ).groupby("possession").sum()
    loc_y = own["location_y"]
    central = own.assign(_central=((loc_y >= Y_EDGES[0]) & (loc_y <= Y_EDGES[1])).astype(float))
    pass_len = own.loc[is_pass & own["pass_length"].notna(), ["possession", "pass_length"]]
    g_len = pass_len.groupby("possession")["pass_length"]

    forward = is_pass & ((own["pass_end_x"] - own["location_x"]) > 0)
    shots = own["event_type"] == "Shot"
    flags = own.assign(_pass=is_pass, _completed=completed, _forward=forward, _fc=forward & completed,
                       _carry=carries, _dribble=own["event_type"] == "Dribble", _shot=shots,
                       _goal=shots & (own["shot_outcome"] == "Goal"),
                       _xg=own["shot_xg"].where(shots, 0.0).fillna(0.0))
    sums = flags.groupby("possession")[["_pass", "_completed", "_forward", "_fc", "_carry", "_dribble",
                                        "_shot", "_goal", "_xg"]].sum()
    og = chain_ev[(chain_ev["event_type"] == "Own Goal For") & (chain_ev["team"] == chain_ev["possession_team"])]
    own_goals = og.groupby("possession").size().reindex(keep, fill_value=0)
    # Shots by the team WITHOUT possession inside this chain (quick transitions before
    # StatsBomb opens a new possession): recorded here so no shot is lost.
    opp_shots = chain_ev[(chain_ev["event_type"] == "Shot") & (chain_ev["team"] != chain_ev["possession_team"])]
    g_opp = opp_shots.groupby("possession")

    c = chains.loc[keep]
    out = pd.DataFrame(index=keep)
    out["match_id"] = first["match_id"]
    out["possession"] = keep.astype(int)
    out["team"] = c["team"]
    out["period"] = chain_period.loc[keep].astype(int)
    out["play_pattern"] = g_chain["play_pattern"].first()
    out["start_event_type"] = first["event_type"]
    out["start_index"] = first["index"].astype(int)           # StatsBomb event index of the first own event
    # Origin: restart type of the first own on-ball event (StatsBomb pass/shot type), see open_play.py
    out["start_restart_type"] = restart_action(first["event_type"], first["pass_type"], first["shot_type"]).reindex(keep)
    own_restart = restart_action(own["event_type"], own["pass_type"], own["shot_type"])
    out["n_restart_actions"] = own_restart.notna().groupby(own["possession"]).sum().reindex(keep, fill_value=0).astype(int)
    out["origin"] = classify_origin(out["start_restart_type"], out["play_pattern"], out["start_event_type"])
    out["origin_pattern_conflict"] = origin_pattern_conflict(out["origin"], out["play_pattern"])
    out["start_time"], out["end_time"] = first["timestamp"], last["timestamp"]
    out["start_clock_s"] = g_chain["clock"].first().astype(float)
    out["end_clock_s"] = g_chain["clock"].last().astype(float)
    out["duration_s"] = out["end_clock_s"] - out["start_clock_s"]
    out["start_x"], out["start_y"] = first["location_x"], first["location_y"]
    out["end_x"], out["end_y"] = end_x, end_y
    out["start_zone"] = [zone(x, y) for x, y in zip(out["start_x"], out["start_y"], strict=True)]
    out["end_zone"] = [zone(x, y) for x, y in zip(out["end_x"], out["end_y"], strict=True)]
    out["max_x"] = g_path["x"].max().astype(float)
    out["min_y"] = g_path["y"].min().astype(float)
    out["max_y"] = g_path["y"].max().astype(float)
    out["width_y"] = out["max_y"] - out["min_y"]
    out["net_progression_x"] = (out["end_x"] - out["start_x"]).astype(float)
    out["n_events"] = g_own.size()
    out["n_events_total"] = g_chain.size()
    out["n_passes"] = sums["_pass"].astype(int)
    out["n_completed_passes"] = sums["_completed"].astype(int)
    out["n_forward_passes"] = sums["_forward"].astype(int)
    out["n_completed_forward_passes"] = sums["_fc"].astype(int)
    out["n_carries"] = sums["_carry"].astype(int)
    out["n_dribbles"] = sums["_dribble"].astype(int)
    out["n_shots"] = sums["_shot"].astype(int)
    out["n_players"] = g_own["player_id"].nunique().astype(int)
    out["xg"] = sums["_xg"].astype(float)
    out["has_shot"] = out["n_shots"] > 0
    out["n_goals"] = (sums["_goal"] + own_goals).astype(int)
    out["has_goal"] = out["n_goals"] > 0
    out["n_opponent_shots"] = g_opp.size().reindex(keep, fill_value=0).astype(int)
    out["opponent_xg"] = g_opp["shot_xg"].sum().reindex(keep, fill_value=0.0).astype(float)
    opp_shot_goals = (opp_shots["shot_outcome"] == "Goal").astype(int).groupby(opp_shots["possession"]).sum()
    # Same situation for own goals: the beneficiary ("Own Goal For") won the ball inside this
    # chain and the defender put it in before StatsBomb opened a new possession (e.g. 3754208).
    opp_og = chain_ev[(chain_ev["event_type"] == "Own Goal For") & (chain_ev["team"] != chain_ev["possession_team"])]
    out["n_opponent_goals"] = (opp_shot_goals.reindex(keep, fill_value=0)
                               + opp_og.groupby("possession").size().reindex(keep, fill_value=0)).astype(int)
    out["opponent_goal"] = out["n_opponent_goals"] > 0
    out["forward_distance"] = path_sums["_fwd"].reindex(keep, fill_value=0.0).astype(float)
    out["backward_distance"] = path_sums["_bwd"].reindex(keep, fill_value=0.0).astype(float)
    out["path_length"] = path_sums["_len"].reindex(keep, fill_value=0.0).astype(float)
    g_ord = ordered.groupby("possession")["x"]
    out["path_net_progression"] = (g_ord.last() - g_ord.first()).reindex(keep, fill_value=0.0).astype(float)
    out["lateral_distance"] = path_sums["_lat"].reindex(keep, fill_value=0.0).astype(float)
    out["n_final_third_entries"] = path_sums["_entry"].reindex(keep, fill_value=0).astype(int)
    out["central_share"] = central.groupby("possession")["_central"].mean().reindex(keep).astype(float)
    out["mean_pass_length"] = g_len.mean().reindex(keep).astype(float)          # NaN without passes
    out["n_long_passes"] = (pass_len["pass_length"] >= LONG_PASS_YARDS).groupby(
        pass_len["possession"]).sum().reindex(keep, fill_value=0).astype(int)
    out["reached_attacking_third"] = out["max_x"] >= X_EDGES[1]
    out["is_counter"] = out["play_pattern"] == "From Counter"
    out["from_restart"] = out["play_pattern"].isin(RESTART_PATTERNS)
    same_period = c["next_period"] == c["first_period"]
    out["next_possession_team"] = c["next_team"].where(same_period, None)
    out["next_play_pattern"] = c["next_pattern"].where(same_period, None)
    out["end_reason"] = [
        _end_reason(bool(gl), bool(sh), t, nt if isinstance(nt, str) else None, npat)
        for gl, sh, t, nt, npat in zip(out["has_goal"], out["has_shot"], out["team"],
                                       out["next_possession_team"], out["next_play_pattern"], strict=True)
    ]
    out["outcome"] = out["end_reason"].map(END_REASON_TO_OUTCOME)
    return out[POSSESSION_COLUMNS].reset_index(drop=True)


def validate_possessions(events: pd.DataFrame, possessions: pd.DataFrame) -> dict:
    """Audit the extraction. ``errors`` are hard failures; everything else is reported.

    Checks: duplicate event ids, missing timestamps, missing locations on the
    possession team's on-ball events, ids spanning period boundaries, empty
    sequences (no on-ball action; excluded), single-event sequences, missing
    start/end locations, and reconciliation of shots/goals/xG with match totals.
    """
    _require_single_match(events, "validate_possessions")
    ev = match_events(events)
    errors: list[str] = []
    dup = int(ev["event_id"].duplicated().sum())
    if dup:
        errors.append(f"{dup} duplicate event ids")
    missing_ts = int(ev["time_seconds"].isna().sum())
    if missing_ts:
        errors.append(f"{missing_ts} events without a parseable timestamp")
    all_ids = set(ev["possession"].dropna().astype(int))
    kept = set(possessions["possession"].astype(int))
    play = ev[~ev["event_type"].isin(ADMIN_EVENT_TYPES)]
    own = play[play["team"] == play["possession_team"]]
    on_ball_types = {"Pass", "Carry", "Ball Receipt*", "Shot", "Dribble"}
    no_loc = own[own["event_type"].isin(on_ball_types) & own["location_x"].isna()]
    if possessions[["start_x", "start_y", "end_x", "end_y"]].isna().any().any():
        errors.append("possessions with missing start/end location")
    shots = ev[ev["event_type"] == "Shot"]
    goals = int((shots["shot_outcome"] == "Goal").sum()) + int((ev["event_type"] == "Own Goal For").sum())
    # own shots + shots by the non-possession team inside chains = all shots
    reconcile = {
        "shots": (int(possessions["n_shots"].sum() + possessions["n_opponent_shots"].sum()), len(shots)),
        "goals": (int(possessions["n_goals"].sum() + possessions["n_opponent_goals"].sum()), goals),
        "xg": (round(float(possessions["xg"].sum() + possessions["opponent_xg"].sum()), 4),
               round(float(shots["shot_xg"].sum()), 4)),
        "shots_outside_own_possessions": int(possessions["n_opponent_shots"].sum()),
    }
    if reconcile["shots"][0] != reconcile["shots"][1] or abs(reconcile["xg"][0] - reconcile["xg"][1]) > 1e-3:
        errors.append(f"possession totals do not reconcile with the match: {reconcile}")
    # Every goal (shot outcome Goal or Own Goal For, periods 1-4) must sit in exactly one extracted
    # possession: fewer means a goal was lost (e.g. in an excluded chain), more means double counting.
    if reconcile["goals"][0] != reconcile["goals"][1]:
        errors.append(f"goals in possessions != goals in events: {reconcile['goals']}")
    spans = ev.groupby("possession")["period"].nunique()
    own_chain_passes = possessions.groupby("team")["n_passes"].sum()
    all_passes = ev[ev["event_type"] == "Pass"].groupby("team").size()
    return {
        "errors": errors,
        "possession_ids": len(all_ids),
        "extracted": len(kept),
        "excluded_empty_sequences": sorted(all_ids - kept),
        "ids_spanning_periods": sorted(int(i) for i in spans[spans > 1].index),
        "single_event_sequences": int((possessions["n_events"] == 1).sum()),
        "on_ball_events_missing_location": int(len(no_loc)),
        "missing_timestamps": missing_ts,
        "duplicate_event_ids": dup,
        "reconciliation": reconcile,
        "same_team_consecutive": int((possessions["team"] == possessions["team"].shift()).sum()),
        "opponent_event_share": round(float((ev["team"] != ev["possession_team"]).mean()), 3),
        # Passes by the team *without* possession (mostly one-touch recovery passes made
        # before control was established, which StatsBomb keeps in the opponent's chain).
        "passes_outside_own_possessions": (all_passes - own_chain_passes.reindex(all_passes.index, fill_value=0))
        .astype(int).to_dict(),
    }


possession_report = validate_possessions  # backwards-compatible name used in Day 2 notebooks/tests


# Events that do not show who controls the ball (used to locate the moment of loss / regain).
_NOT_CONTROL = frozenset({"Pressure", "Foul Committed", "Foul Won", "Block", "Dribbled Past", "Ball Receipt*", "Duel"})

# Event columns opponent_chain_shots reads: callers can load only these (memory).
OPPONENT_CHAIN_SHOT_EVENT_COLUMNS = [
    "match_id", "event_id", "index", "period", "time_seconds", "event_type", "team", "possession",
    "possession_team", "play_pattern", "location_x", "location_y", "shot_xg", "shot_outcome",
]

OPPONENT_CHAIN_SHOT_COLUMNS = [
    "match_id", "possession", "shot_event_id", "possession_team", "shooting_team", "play_pattern",
    "last_control_event", "regain_event", "regain_x", "regain_y", "time_loss_to_shot_s",
    "time_regain_to_shot_s", "n_shooting_team_actions", "shot_x", "shot_y", "xg", "goal",
]


def opponent_chain_shots(events: pd.DataFrame) -> pd.DataFrame:
    """One row per shot taken by the team WITHOUT possession inside a possession chain.

    StatsBomb sometimes keeps the chain of the team that lost the ball when the other
    team wins it and shoots quickly. These shots are counted on the chain as
    ``n_opponent_shots``; this function describes each one as a transition:

    * ``last_control_event``: last event of the possession team that shows control of
      the ball (pressures, duels, fouls, blocks and receipts are skipped);
    * ``regain_event`` / ``regain_x, regain_y``: first control event of the shooting
      team after that (its own left-to-right frame); the shot itself if none;
    * ``time_loss_to_shot_s`` / ``time_regain_to_shot_s``: monotonic period clock;
    * ``n_shooting_team_actions``: control events of the shooting team from the regain
      to the shot (the shot excluded).

    Descriptive only: it does not decide that the sequence *was* a counter-attack.
    """
    ev = match_events(events)
    is_opp_shot = (ev["event_type"] == "Shot") & (ev["team"] != ev["possession_team"])
    if not is_opp_shot.any():
        return pd.DataFrame(columns=OPPONENT_CHAIN_SHOT_COLUMNS)
    ev = ev.sort_values(["match_id", "index"])
    clock = pd.concat([period_clock(g) for _, g in ev.groupby("match_id")])
    ev = ev.assign(_clock=clock.reindex(ev.index))
    targets = set(map(tuple, ev.loc[is_opp_shot.reindex(ev.index), ["match_id", "possession"]].to_numpy()))
    rows = []
    # Only the chains that contain such a shot are walked (a few per match).
    for key, chain_all in ev.groupby(["match_id", "possession"], sort=True):
        if key not in targets:
            continue
        chain_shots = chain_all[(chain_all["event_type"] == "Shot") & (chain_all["team"] != chain_all["possession_team"])]
        for _, shot in chain_shots.iterrows():
            chain = chain_all[chain_all["index"] < shot["index"]]
            control = chain[~chain["event_type"].isin(_NOT_CONTROL)]
            lost = control[control["team"] == shot["possession_team"]]
            last = lost.iloc[-1] if len(lost) else None
            after = control[control["team"] == shot["team"]]
            if last is not None:
                after = after[after["index"] > last["index"]]
            regain = after.iloc[0] if len(after) else shot
            rows.append({
                "match_id": shot["match_id"], "possession": shot["possession"], "shot_event_id": shot["event_id"],
                "possession_team": shot["possession_team"], "shooting_team": shot["team"],
                "play_pattern": shot["play_pattern"],
                "last_control_event": None if last is None else last["event_type"],
                "regain_event": regain["event_type"], "regain_x": regain["location_x"], "regain_y": regain["location_y"],
                "time_loss_to_shot_s": np.nan if last is None else shot["_clock"] - last["_clock"],
                "time_regain_to_shot_s": shot["_clock"] - regain["_clock"],
                "n_shooting_team_actions": len(after),
                "shot_x": shot["location_x"], "shot_y": shot["location_y"],
                "xg": shot["shot_xg"], "goal": shot["shot_outcome"] == "Goal",
            })
    return pd.DataFrame(rows, columns=OPPONENT_CHAIN_SHOT_COLUMNS)


def ordered_path(events: pd.DataFrame, possession: int) -> pd.DataFrame:
    """Ordered ball path of one possession (same definition as ``forward_distance``):
    each own on-ball event's location, followed by its end if the ball got there
    (completed pass end, carry end). Columns: index, event_type, x, y."""
    _require_single_match(events, "ordered_path")
    ev = match_events(events)
    own = ev[(ev["possession"] == possession) & (ev["team"] == ev["possession_team"])
             & ~ev["event_type"].isin(ADMIN_EVENT_TYPES) & ev["location_x"].notna()]
    if own.empty:
        raise ValueError(f"possession {possession} has no own on-ball event")
    own = own[own["period"] == own["period"].iloc[0]]
    completed = (own["event_type"] == "Pass") & own["pass_outcome"].isna()
    carries = own["event_type"] == "Carry"
    cols = ["index", "event_type"]
    path = pd.concat([
        own[cols + ["location_x", "location_y"]].set_axis(cols + ["x", "y"], axis=1).assign(_step=0),
        own.loc[completed, cols + ["pass_end_x", "pass_end_y"]].set_axis(cols + ["x", "y"], axis=1).assign(_step=1),
        own.loc[carries, cols + ["carry_end_x", "carry_end_y"]].set_axis(cols + ["x", "y"], axis=1).assign(_step=1),
    ]).dropna(subset=["x", "y"]).sort_values(["index", "_step"], kind="stable")
    return path.drop(columns="_step").reset_index(drop=True)
