"""Day 1 analysis: load the documented matches, validate, compute metrics, plot.

    python scripts/day1_analysis.py

Reads config/day1_matches.json, downloads only those matches (cached after the
first run) and writes, all git-ignored:
    data/processed/metrics/*.csv
    data/processed/reports/day1_metrics.md, orientation.csv
    data/processed/visualizations/*.png
"""

from __future__ import annotations

import json
import logging

import matplotlib

matplotlib.use("Agg")  # script runs headless; set before pyplot is imported

import pandas as pd  # noqa: E402

from footnol.analytics import basic_metrics as bm  # noqa: E402
from footnol.data.loader import StatsBombLoader, validate_events  # noqa: E402
from footnol.paths import CONFIG_DIR, METRICS_DIR, REPORTS_DIR, VISUALIZATION_DIR  # noqa: E402
from footnol.visualization import pitch  # noqa: E402

logger = logging.getLogger("day1_analysis")

# Players used for the single-player plots. Names are exactly as they appear in
# StatsBomb's 2015/16 data; Özil was chosen because he started every Day 1
# match and was Arsenal's main creator that season.
FOCUS_PLAYER = "Mesut Özil"


def md(df: pd.DataFrame) -> str:
    df = df.reset_index() if df.index.name else df
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns)
    rows = ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, *rows])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = json.loads((CONFIG_DIR / "day1_matches.json").read_text())
    loader = StatsBombLoader()
    meta = loader.matches(cfg["competition_id"], cfg["season_id"]).set_index("match_id")
    team = cfg["team"]
    for d in (METRICS_DIR, REPORTS_DIR, VISUALIZATION_DIR):
        d.mkdir(parents=True, exist_ok=True)

    team_rows, player_rows, orient_rows, report = [], [], [], ["# Day 1 metrics (generated)\n"]
    for m in cfg["matches"]:
        mid = m["match_id"]
        events, lineups = loader.events(mid), loader.lineups(mid)
        check = validate_events(events, lineups)
        if not check.ok:
            raise RuntimeError(f"match {mid} failed validation: {check.errors}")

        ts = bm.team_match_summary(events)
        goals = bm.reconcile_goals(ts, meta.loc[mid].to_dict() | {"match_id": mid})
        ps = bm.player_match_summary(events)
        orient = pitch.orientation_report(events).assign(match_id=mid)
        team_rows.append(ts.reset_index())
        player_rows.append(ps)
        orient_rows.append(orient.reset_index())
        report += [f"## {m['label']} (match_id {mid})\n",
                   f"Goals reconciled with official score: {goals}\n",
                   md(ts.drop(columns="match_id")), "",
                   f"### {team} players\n",
                   md(ps[ps["team"] == team].drop(columns=["match_id", "team", "player_id"])), ""]

        tag = f"{mid}"
        pitch.save_figure(pitch.plot_pass_map(events, team, title=f"{team} pass map · {m['label']}"),
                          VISUALIZATION_DIR / f"pass_map_{team.lower()}_{tag}.png")
        pitch.save_figure(pitch.plot_shot_map(events, team, title=f"{team} shots · {m['label']}", lineups=lineups),
                          VISUALIZATION_DIR / f"shot_map_{team.lower()}_{tag}.png")
        if m["role"] == "primary demo match":
            pitch.save_figure(pitch.plot_pass_map(events, team, player=FOCUS_PLAYER,
                                                  title=f"{FOCUS_PLAYER} pass map · {m['label']}"),
                              VISUALIZATION_DIR / f"pass_map_ozil_{tag}.png")
            pitch.save_figure(pitch.plot_event_heatmap(events, FOCUS_PLAYER,
                                                       title=f"{FOCUS_PLAYER}: event-location heatmap · {m['label']}"),
                              VISUALIZATION_DIR / f"event_heatmap_ozil_{tag}.png")
            pitch.save_figure(pitch.plot_passing_network(events, team, lineups,
                                                         title=f"{team} passing network · {m['label']}"),
                              VISUALIZATION_DIR / f"passing_network_{team.lower()}_{tag}.png")
        logger.info("match %s done", mid)

    teams = pd.concat(team_rows, ignore_index=True)
    players = pd.concat(player_rows, ignore_index=True)
    totals = bm.aggregate_player_summaries([players[players["team"] == team]])
    teams.to_csv(METRICS_DIR / "team_match_summary.csv", index=False)
    players.to_csv(METRICS_DIR / "player_match_summary.csv", index=False)
    totals.to_csv(METRICS_DIR / f"{team.lower()}_player_totals_day1.csv", index=False)
    pd.concat(orient_rows).to_csv(REPORTS_DIR / "orientation.csv", index=False)
    report += [f"## {team} player totals across the {len(cfg['matches'])} Day 1 matches\n",
               md(totals.drop(columns=["team", "player_id"])), ""]
    (REPORTS_DIR / "day1_metrics.md").write_text("\n".join(report), encoding="utf-8")
    print(teams.to_string(index=False))
    print(sorted(p.name for p in VISUALIZATION_DIR.glob("*.png")))


if __name__ == "__main__":
    main()
