"""Season report for a team: Team Intelligence v1, player per-90, possession profile, league baseline.

    python scripts/process_season.py                 # first: the team's matches
    python scripts/process_season.py --all-teams     # optional: league baseline
    python scripts/season_report.py

The league comparison is produced only when *every* match of the season has been
processed (checked against metadata); otherwise the report says so and skips it,
so a partial league never masquerades as a baseline.
Outputs (git-ignored): data/processed/reports/season_<team>_<season>.md, CSVs, figures.
"""

from __future__ import annotations

import json
import logging

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from footnol.analytics import season as se  # noqa: E402
from footnol.data.loader import StatsBombLoader  # noqa: E402
from footnol.paths import CONFIG_DIR, METRICS_DIR, REPORTS_DIR, VISUALIZATION_DIR  # noqa: E402
from footnol.pipeline.season import SeasonStore  # noqa: E402
from footnol.visualization import pitch  # noqa: E402

COMPARE = [
    "points_per_match", "goals_for_per_match", "goals_against_per_match", "xg_per_match",
    "xg_against_per_match", "shots_per_match", "shots_against_per_match", "pass_completion_pct",
    "avg_possession_pass_share", "avg_possession_time_share",
]
POSSESSION_COMPARE = ["possessions_per_match", "share_reaching_final_third", "share_ending_in_shot",
                      "xg_per_possession", "avg_passes", "avg_duration_s", "share_counter"]


def md(df: pd.DataFrame, floatfmt: int = 2) -> str:
    if not isinstance(df.index, pd.RangeIndex):  # keep meaningful row labels (team, metric, ...)
        df = df.rename_axis(df.index.name or "metric").reset_index()
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else f"{v:.{floatfmt}f}"
        return "" if v is None else str(v)
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns)
    return "\n".join([head, *["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]])


def possession_profile(poss: pd.DataFrame) -> pd.DataFrame:
    """Per-team possession style indicators (per match and per possession)."""
    g = poss.groupby("team")
    return pd.DataFrame({
        "possessions": g.size(),
        "possessions_per_match": g.size() / g["match_id"].nunique(),
        "share_reaching_final_third": 100 * g["reached_final_third"].mean(),
        "share_ending_in_shot": 100 * g["has_shot"].mean(),
        "xg_per_possession": g["xg"].mean(),
        "avg_passes": g["n_passes"].mean(),
        "avg_duration_s": g["duration_s"].mean(),
        "share_counter": 100 * g["is_counter"].mean(),
    })


def percentile_chart(p: pd.DataFrame, team: str, title: str, path) -> None:
    p = p.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(p) + 1.6), facecolor=pitch.SURFACE)
    fig.subplots_adjust(left=0.36, right=0.93, top=0.84, bottom=0.12)
    ax.barh(p["metric"], p["percentile"], color=pitch.SERIES_1, height=0.55)
    ax.axvline(50, color=pitch.TEXT_SECONDARY, lw=1, ls=(0, (3, 2)))
    for y, (_, r) in enumerate(p.iterrows()):
        ax.text(r["percentile"] + 1.5, y, f"{r['value']:.2f}  (#{r['rank']}/{r['of']})", va="center",
                fontsize=8.5, color=pitch.TEXT_PRIMARY)
    ax.set_xlim(0, 125)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.tick_params(colors=pitch.TEXT_SECONDARY, labelsize=9, length=0)
    ax.set_yticks(range(len(p)), [m.replace("_", " ") for m in p["metric"]], color=pitch.TEXT_PRIMARY)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(pitch.PITCH_LINES)
    ax.set_xlabel("percentile vs the other 19 teams (100 = best; for style metrics: highest)", fontsize=9,
                  color=pitch.TEXT_SECONDARY)
    fig.text(0.03, 0.95, title, fontsize=13, fontweight="bold", color=pitch.TEXT_PRIMARY, va="top")
    fig.text(0.03, 0.895, f"{team} · per-match rates, all 20 teams, all 380 matches · dashed line = median team",
             fontsize=9, color=pitch.TEXT_SECONDARY, va="top")
    fig.text(0.03, 0.015, "Possession shares are event-based estimates   ·   Data: Hudl StatsBomb Open Data",
             fontsize=7.5, color=pitch.TEXT_SECONDARY)
    pitch.save_figure(pitch.add_logo(fig, pitch.statsbomb_logo_path(), width=0.12), path)


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    cfg = json.loads((CONFIG_DIR / "day1_matches.json").read_text())
    cid, sid, team = cfg["competition_id"], cfg["season_id"], cfg["team"]
    loader = StatsBombLoader(allow_download=False)
    store = SeasonStore(cid, sid)
    meta = loader.matches(cid, sid)
    team_ids = meta.loc[(meta["home_team"] == team) | (meta["away_team"] == team), "match_id"]
    processed = {int(p.stem) for p in (store.root / "manifests").glob("*.json")}
    missing_team = sorted(set(team_ids) - processed)
    if missing_team:
        raise SystemExit(f"{len(missing_team)} {team} matches not processed yet: run scripts/process_season.py")
    league_complete = set(meta["match_id"]) <= processed

    results = se.team_match_results(store.read_table("team_match", team_ids), meta)
    summary = se.league_table(results[results["team"] == team]).loc[team].drop("position")
    players = se.player_season_summary(store.read_table("player_match", team_ids), team)
    poss_team = store.read_table("possessions", team_ids)
    profile = possession_profile(poss_team)

    slug = f"{team.lower().replace(' ', '_')}_{cid}_{sid}"
    for d in (METRICS_DIR, REPORTS_DIR, VISUALIZATION_DIR):
        d.mkdir(parents=True, exist_ok=True)
    players.to_csv(METRICS_DIR / f"players_season_{slug}.csv", index=False)
    results[results["team"] == team].to_csv(METRICS_DIR / f"team_matches_{slug}.csv", index=False)

    lines = [f"# {team}: season report, {meta['competition'].iloc[0]} {meta['season'].iloc[0]} (generated)\n",
             f"Matches processed: {len(team_ids)} / {len(team_ids)} ({team}); league coverage: "
             f"{len(processed & set(meta['match_id']))} / {len(meta)} matches.\n",
             "## Team Intelligence v1\n",
             "Results and goals use official scores; every match's event-derived goals were checked against them. "
             "Possession values are event-based estimates (mean of per-match values), not official statistics.\n",
             md(summary.to_frame("value")), "",
             "## Players (season totals and per-90)\n",
             f"Per-90 uses event-derived clock minutes (stoppage time included). `meets_min_minutes` = at least "
             f"{se.DEFAULT_MIN_MINUTES} minutes. NaN = undefined (0 or unknown minutes), not zero.\n",
             md(players[["player", "main_position", "appearances", "minutes", "goals", "assists", "shots", "xg",
                         "passes", "passes_completed", "pass_completion_pct", "key_passes", "goals_per90",
                         "xg_per90", "shots_per90", "passes_per90", "meets_min_minutes"]]), ""]

    if league_complete:
        all_results = se.team_match_results(store.read_table("team_match"), meta)
        table = se.league_table(all_results)
        table.to_csv(METRICS_DIR / f"league_table_{cid}_{sid}.csv")
        perc = se.league_percentiles(table, team, COMPARE)
        league_poss = possession_profile(store.read_table("possessions"))
        poss_perc = se.league_percentiles(league_poss, team, POSSESSION_COMPARE)
        percentile_chart(perc, team, f"{team} vs the {meta['season'].iloc[0]} Premier League",
                         VISUALIZATION_DIR / f"league_percentiles_{slug}.png")
        lines += ["## League baseline\n",
                  "Comparison group: all teams of the season, each over all of its processed matches; "
                  "rates are per match so totals are never compared directly.\n",
                  "### League table (reconstructed from processed matches)\n",
                  md(table[["position", "matches", "wins", "draws", "losses", "points", "goals_for", "goals_against",
                            "xg_per_match", "xg_against_per_match", "avg_possession_pass_share"]]), "",
                  f"### {team} percentiles\n", md(perc), "",
                  "### Possession profile vs league\n", md(poss_perc, floatfmt=3), ""]
    else:
        lines += ["## League baseline\n",
                  f"Skipped: only {len(processed & set(meta['match_id']))} of {len(meta)} league matches are "
                  "processed. Run `python scripts/process_season.py --all-teams`.\n"]

    lines += [f"## {team} possession profile\n", md(profile.loc[[team]].T.rename(columns={team: "value"})), "",
              "### How possessions end\n",
              md(poss_team[poss_team["team"] == team]["end_reason"].value_counts().rename("possessions").to_frame()), ""]
    out = REPORTS_DIR / f"season_{slug}.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(summary.to_string())
    print(f"league complete: {league_complete}\nwrote {out}")


if __name__ == "__main__":
    main()
