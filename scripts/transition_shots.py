"""Shots taken inside the opponent's possession chain (quick transitions), league-wide.

    python scripts/process_season.py --all-teams
    python scripts/transition_shots.py

StatsBomb sometimes does not open a new possession when the ball is won and a shot
follows quickly; the shot then sits in the chain of the team that lost the ball.
This script lists every such shot (``opponent_chain_shots``) and, for scale, counts
the comparable situations that StatsBomb *did* record as a separate possession.
Writes data/processed/reports/opponent_chain_shots.csv and transition_shots.md.
Descriptive only. Memory: events are read one match at a time and only the columns
``EVENT_COLUMNS_NEEDED`` (the whole season's events never sit in memory together).
"""

from __future__ import annotations

import json
import logging

import pandas as pd

from footnol.analytics.possessions import OPPONENT_CHAIN_SHOT_EVENT_COLUMNS, opponent_chain_shots
from footnol.data.loader import StatsBombLoader
from footnol.paths import CONFIG_DIR, REPORTS_DIR
from footnol.pipeline.season import SeasonStore

EVENT_COLUMNS_NEEDED = [*OPPONENT_CHAIN_SHOT_EVENT_COLUMNS, "shot_type"]  # + shot_type for the open-play rate
POSSESSION_COLUMNS_NEEDED = ["match_id", "n_opponent_shots", "start_event_type", "start_x", "has_shot",
                             "duration_s", "has_goal"]
FAST_S = 10.0          # "quick": shot within 10 s
HIGH_X = 80.0          # regain in the attacking third (own frame)


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    cfg = json.loads((CONFIG_DIR / "day1_matches.json").read_text())
    cid, sid, team = cfg["competition_id"], cfg["season_id"], cfg["team"]
    meta = StatsBombLoader(allow_download=False).matches(cid, sid)
    store = SeasonStore(cid, sid)
    done = {int(p.stem) for p in (store.root / "manifests").glob("*.json")}
    if not set(meta["match_id"]) <= done:
        raise SystemExit("league incomplete: run scripts/process_season.py --all-teams")

    tables, n_open_play, n_open_play_goals = [], 0, 0
    for match_id in sorted(meta["match_id"]):
        ev = pd.read_parquet(store.table_path("events", match_id), columns=EVENT_COLUMNS_NEEDED)
        tables.append(opponent_chain_shots(ev))
        op = ev[(ev["event_type"] == "Shot") & (ev["shot_type"] == "Open Play") & (ev["period"] < 5)]
        n_open_play += len(op)
        n_open_play_goals += int((op["shot_outcome"] == "Goal").sum())
        del ev, op
    t = pd.concat([x for x in tables if not x.empty], ignore_index=True)
    t = t.sort_values(["match_id", "possession", "shot_event_id"]).reset_index(drop=True)
    poss = pd.concat([pd.read_parquet(store.table_path("possessions", m), columns=POSSESSION_COLUMNS_NEEDED)
                      for m in sorted(meta["match_id"])], ignore_index=True)
    if int(t.shape[0]) != int(poss["n_opponent_shots"].sum()):
        raise SystemExit(f"mismatch: {len(t)} shots vs n_opponent_shots {int(poss['n_opponent_shots'].sum())}")

    # Comparable situations recorded as their own possession (approximate: duration of the
    # possession, not time since the loss).
    sep = poss[poss["start_event_type"].isin(["Ball Recovery", "Interception"]) & (poss["start_x"] >= HIGH_X)]
    sep_fast = sep[sep["has_shot"] & (sep["duration_s"] <= FAST_S)]

    fast_high = t[(t["time_loss_to_shot_s"] <= FAST_S) & (t["regain_x"] >= HIGH_X)]
    s = {
        "shots": len(t), "goals": int(t["goal"].sum()), "xg": round(float(t["xg"].sum()), 2),
        "matches": int(t["match_id"].nunique()),
        "median_time_loss_to_shot_s": round(float(t["time_loss_to_shot_s"].median()), 1),
        "share_within_5s": round(float((t["time_loss_to_shot_s"] <= 5).mean()), 3),
        "share_within_10s": round(float((t["time_loss_to_shot_s"] <= FAST_S).mean()), 3),
        "median_regain_x": round(float(t["regain_x"].median()), 1),
        "share_regain_attacking_third": round(float((t["regain_x"] >= HIGH_X).mean()), 3),
        "median_actions_regain_to_shot": float(t["n_shooting_team_actions"].median()),
        "goal_rate": round(float(t["goal"].mean()), 3),
        "league_open_play_goal_rate": round(n_open_play_goals / n_open_play, 3),
        "inside_chain_fast_high": len(fast_high), "inside_chain_fast_high_goals": int(fast_high["goal"].sum()),
        "separate_possession_fast_high": len(sep_fast), "separate_possession_fast_high_goals": int(sep_fast["has_goal"].sum()),
        f"{team}_shooting": int((t["shooting_team"] == team).sum()),
        f"{team}_shooting_goals": int(t.loc[t["shooting_team"] == team, "goal"].sum()),
        f"against_{team}": int((t["possession_team"] == team).sum()),
        f"against_{team}_goals": int(t.loc[t["possession_team"] == team, "goal"].sum()),
    }
    regain = t["regain_event"].value_counts().to_dict()
    lost = t["last_control_event"].value_counts().to_dict()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    t.to_csv(REPORTS_DIR / "opponent_chain_shots.csv", index=False)
    lines = ["# Shots inside the opponent's possession chain (generated)\n",
             f"StatsBomb Open Data, competition {cid}, season {sid}, {len(meta)} matches. Descriptive only.\n",
             "| quantity | value |", "|---|---|", *[f"| {k} | {v} |" for k, v in s.items()],
             "", f"Regain event: {regain}", "", f"Last control event of the team that lost the ball: {lost}", ""]
    (REPORTS_DIR / "transition_shots.md").write_text("\n".join(lines), encoding="utf-8")
    print(pd.Series(s).to_string())
    print("regain:", regain)
    print("lost by:", lost)


if __name__ == "__main__":
    main()
