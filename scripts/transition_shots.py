"""Shots taken inside the opponent's possession chain (quick transitions), league-wide.

    python scripts/process_season.py --all-teams
    python scripts/transition_shots.py

StatsBomb sometimes does not open a new possession when the ball is won and a shot
follows quickly; the shot then sits in the chain of the team that lost the ball.
This script lists every such shot (``opponent_chain_shots``) and, for scale, counts
the comparable situations that StatsBomb *did* record as a separate possession.
Writes data/processed/reports/opponent_chain_shots.csv and transition_shots.md.
Descriptive only.
"""

from __future__ import annotations

import json
import logging

import pandas as pd

from footnol.analytics.possessions import opponent_chain_shots
from footnol.data.loader import StatsBombLoader
from footnol.paths import CONFIG_DIR, REPORTS_DIR
from footnol.pipeline.season import SeasonStore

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

    events = store.read_table("events")
    poss = store.read_table("possessions")
    t = opponent_chain_shots(events).sort_values(["match_id", "possession"]).reset_index(drop=True)
    if int(t.shape[0]) != int(poss["n_opponent_shots"].sum()):
        raise SystemExit(f"mismatch: {len(t)} shots vs n_opponent_shots {int(poss['n_opponent_shots'].sum())}")

    # Comparable situations recorded as their own possession (approximate: duration of the
    # possession, not time since the loss).
    sep = poss[poss["start_event_type"].isin(["Ball Recovery", "Interception"]) & (poss["start_x"] >= HIGH_X)]
    sep_fast = sep[sep["has_shot"] & (sep["duration_s"] <= FAST_S)]
    op_shots = events[(events["event_type"] == "Shot") & (events["shot_type"] == "Open Play") & (events["period"] < 5)]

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
        "league_open_play_goal_rate": round(float((op_shots["shot_outcome"] == "Goal").mean()), 3),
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
