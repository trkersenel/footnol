"""How each possession began: a conservative regain classification from StatsBomb events (Day 6).

Rules (docs/REGAIN_METHODOLOGY.md), first match wins, for a possession of team T whose first own on-ball
event is ``e1``:

1. ``restart`` - Day 4 origin is a restart type or a drop ball (open_play.py). Never a turnover.
2. ``same_team`` - the previous possession (the possession of the last on-ball event before ``e1``) was
   also T's: a new possession id without a change of team. No earlier on-ball event in the period ->
   ``unknown`` (whether the team changed cannot be established).
3. ``goalkeeper`` - an own Goal Keeper event that ends with the keeper holding the ball (Collected,
   Smother, saves, Keeper Sweeper with a Claim/Won/Success outcome). The play pattern From Keeper is not
   used: manual inspection showed StatsBomb assigns it to every possession in the phase after a keeper's
   distribution, including the *opponent's* interception of that distribution.
4. ``interception`` - an own Interception with outcome Won or Success In Play, or ``e1`` is a pass of
   type Interception. Lost In Play / Lost Out never count.
5. ``tackle_duel`` - an own Duel of type Tackle with outcome Won or Success In Play, or an own 50/50
   with outcome Won or Success To Team.
6. ``opponent_error`` - an opponent Miscontrol or Dispossessed (rule 5 has priority when T also won a tackle).
7. ``ball_recovery`` - an own Ball Recovery that is neither a recovery failure nor offensive, or ``e1``
   is a pass of type Recovery.
8. ``loose_ball_other`` - an own offensive Ball Recovery, Clearance or Block.
9. ``unknown`` - nothing above.

Rules 3-8 look at the **evidence window**: the ``WINDOW`` on-ball events before ``e1`` (any team,
same period, ordered by StatsBomb event ``index`` - never by timestamp) that belong to the previous
possession or to this one, and ``e1`` itself. Regain events are often filed in the *opponent's*
possession (only about a third of Interceptions and under half of Duels sit in the winner's own
possession), so ``e1`` alone is not enough; events of any earlier possession are never evidence (an
opponent's Dispossessed before their own goal kick says nothing about how the goal kick was won back).

Regain location: the evidence event, except for ``opponent_error``, where the evidence is the opponent's
mistake and the location is T's first located touch after it (``own_touch_after_error``); else ``e1``.

Coordinates: StatsBomb records each event in the acting team's frame. Opponent events are mirrored
(x -> 120 - x, y -> 80 - y) into T's frame. Missing locations stay missing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from footnol.analytics.open_play import RESTART_TYPES
from footnol.analytics.possessions import ADMIN_EVENT_TYPES

WINDOW = 5
REGAIN_TYPES = ("interception", "tackle_duel", "opponent_error", "ball_recovery", "loose_ball_other",
                "goalkeeper", "restart", "same_team", "unknown")
REGAIN_LIKE = ("interception", "tackle_duel", "opponent_error", "ball_recovery", "loose_ball_other", "goalkeeper")
GK_HOLD_TYPES = frozenset({"Collected", "Smother", "Shot Saved", "Shot Saved Off Target", "Shot Saved to Post",
                           "Save", "Saved to Post", "Penalty Saved", "Penalty Saved to Post"})
GK_SWEEPER_OUTCOMES = frozenset({"Claim", "Won", "Success", "Success In Play"})
INTERCEPTION_WON = frozenset({"Won", "Success In Play"})
TACKLE_WON = frozenset({"Won", "Success In Play"})
FIFTY_WON = frozenset({"Won", "Success To Team"})
OPPONENT_ERRORS = frozenset({"Miscontrol", "Dispossessed"})
EVENT_COLUMNS_NEEDED = ["match_id", "event_id", "index", "period", "possession", "possession_team", "team",
                        "event_type", "location_x", "location_y", "outcome", "detail_type", "pass_type",
                        "ball_recovery_offensive", "ball_recovery_failure", "play_pattern"]
OUTPUT_COLUMNS = ["match_id", "possession", "team", "regain_type", "regain_type_broad", "evidence_event_id",
                  "evidence_event_type", "evidence_index", "evidence_by_opponent", "prev_possession",
                  "prev_possession_team", "prev_is_opponent", "regain_x", "regain_y", "regain_location_source",
                  "first_event_x", "first_event_y", "prev_end_x", "prev_end_y"]


def _mirror(x, y, by_opponent: bool):
    if by_opponent:
        return (120.0 - x if pd.notna(x) else np.nan), (80.0 - y if pd.notna(y) else np.nan)
    return (x if pd.notna(x) else np.nan), (y if pd.notna(y) else np.nan)


def _match_rule(win: pd.DataFrame, e1: pd.Series, team: str, broad: bool) -> tuple[str, pd.Series | None]:
    """Rules 3-9 on one evidence window (rows ordered by index, ``e1`` last)."""
    own = win[win["team"] == team]
    opp = win[win["team"] != team]

    def last(rows: pd.DataFrame):
        return rows.iloc[-1] if len(rows) else None

    gk = own[(own["event_type"] == "Goal Keeper") & (own["detail_type"].isin(GK_HOLD_TYPES) | (
        (own["detail_type"] == "Keeper Sweeper") & own["outcome"].isin(GK_SWEEPER_OUTCOMES)))]
    if len(gk):                     # play pattern "From Keeper" is NOT used: StatsBomb gives it to the whole
        return "goalkeeper", last(gk)   # phase after a keeper's distribution, including the opponent's regain
    inter = own[(own["event_type"] == "Interception") & (True if broad else own["outcome"].isin(INTERCEPTION_WON))]
    if len(inter):
        return "interception", last(inter)
    if e1["event_type"] == "Pass" and e1["pass_type"] == "Interception":
        return "interception", e1
    tackle = own[((own["event_type"] == "Duel") & (own["detail_type"] == "Tackle")
                  & (True if broad else own["outcome"].isin(TACKLE_WON)))
                 | ((own["event_type"] == "50/50") & own["outcome"].isin(FIFTY_WON))]
    if len(tackle):
        return "tackle_duel", last(tackle)
    err = opp[opp["event_type"].isin(OPPONENT_ERRORS)]
    if len(err):
        return "opponent_error", last(err)
    rec = own[(own["event_type"] == "Ball Recovery") & ~own["ball_recovery_failure"].astype(bool)
              & ~own["ball_recovery_offensive"].astype(bool)]
    if len(rec):
        return "ball_recovery", last(rec)
    if e1["event_type"] == "Pass" and e1["pass_type"] == "Recovery":
        return "ball_recovery", e1
    loose = own[((own["event_type"] == "Ball Recovery") & own["ball_recovery_offensive"].astype(bool)
                 & ~own["ball_recovery_failure"].astype(bool)) | own["event_type"].isin(["Clearance", "Block"])]
    if len(loose):
        return "loose_ball_other", last(loose)
    return "unknown", None


def classify_match(events: pd.DataFrame, possessions: pd.DataFrame, window: int = WINDOW) -> pd.DataFrame:
    """Regain label, evidence and locations for every possession of **one** match.

    ``possessions`` needs match_id, possession, team, start_index, origin (pipeline >= 2.8);
    ``events`` the columns in :data:`EVENT_COLUMNS_NEEDED` (pipeline >= 2.9)."""
    if events["match_id"].nunique() > 1 or possessions["match_id"].nunique() > 1:
        raise ValueError("classify_match takes one match")
    missing = set(EVENT_COLUMNS_NEEDED) - set(events.columns)
    if missing:
        raise KeyError(f"events lack {sorted(missing)} (pipeline >= 2.9)")
    ev = events[(events["period"] < 5) & ~events["event_type"].isin(ADMIN_EVENT_TYPES)]
    ev = ev.sort_values("index", kind="stable").reset_index(drop=True)
    pos_of_index = pd.Series(ev.index, index=ev["index"])
    rows = []
    for p in possessions.itertuples(index=False):
        if p.start_index not in pos_of_index.index:
            raise ValueError(f"possession {p.possession}: start index {p.start_index} not among on-ball events")
        k = int(pos_of_index[p.start_index])
        e1 = ev.iloc[k]
        before = ev.iloc[:k]
        before = before[(before["period"] == e1["period"])]
        prev_rows = before[before["possession"] != p.possession]
        prev = prev_rows.iloc[-1] if len(prev_rows) else None
        prev_team = prev["possession_team"] if prev is not None else None
        out = {"match_id": p.match_id, "possession": p.possession, "team": p.team,
               "prev_possession": prev["possession"] if prev is not None else np.nan,
               "prev_possession_team": prev_team,
               "prev_is_opponent": (prev_team is not None) and (prev_team != p.team),
               "first_event_x": e1["location_x"], "first_event_y": e1["location_y"]}
        if prev is not None:
            pe = before[(before["possession"] == prev["possession"]) & (before["team"] == prev_team)
                        & before["location_x"].notna()]
            if len(pe):
                out["prev_end_x"], out["prev_end_y"] = _mirror(pe.iloc[-1]["location_x"], pe.iloc[-1]["location_y"],
                                                               prev_team != p.team)
        recent = before.iloc[-window:] if window > 0 else before.iloc[:0]
        if prev is not None:                                # never evidence from an earlier possession
            recent = recent[recent["possession"].isin([prev["possession"], p.possession])]
        win = pd.concat([recent, e1.to_frame().T])
        if p.origin in RESTART_TYPES or p.origin == "drop_ball":
            label, broad, evid = "restart", "restart", e1
        elif prev is None:                                  # nothing earlier in the period: team change unknown
            label, broad, evid = "unknown", "unknown", None
        elif prev_team == p.team:
            label, broad, evid = "same_team", "same_team", None
        else:
            label, evid = _match_rule(win, e1, p.team, broad=False)
            broad, _ = _match_rule(win, e1, p.team, broad=True)
        out.update(regain_type=label, regain_type_broad=broad)
        if evid is not None:
            by_opp = evid["team"] != p.team
            out.update(evidence_event_id=evid["event_id"], evidence_event_type=evid["event_type"],
                       evidence_index=evid["index"], evidence_by_opponent=bool(by_opp))
            if label == "opponent_error":                   # where T first touched the ball after the mistake
                touch = win[(win["team"] == p.team) & (win["index"] > evid["index"]) & win["location_x"].notna()
                            & win["location_y"].notna()]
                if len(touch):
                    out.update(regain_x=touch.iloc[0]["location_x"], regain_y=touch.iloc[0]["location_y"],
                               regain_location_source="own_touch_after_error")
            else:
                rx, ry = _mirror(evid["location_x"], evid["location_y"], by_opp)
                if pd.notna(rx) and pd.notna(ry):
                    out.update(regain_x=rx, regain_y=ry, regain_location_source="evidence_event")
        if "regain_location_source" not in out and pd.notna(e1["location_x"]) and pd.notna(e1["location_y"]):
            out.update(regain_x=e1["location_x"], regain_y=e1["location_y"], regain_location_source="first_event")
        out.setdefault("regain_location_source", "missing")
        rows.append(out)
    return pd.DataFrame(rows).reindex(columns=OUTPUT_COLUMNS)
