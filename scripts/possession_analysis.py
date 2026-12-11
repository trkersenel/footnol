"""First tactical analysis of a team's possessions (Day 2, section 6).

    python scripts/process_season.py --all-teams   # possessions for the whole league
    python scripts/possession_analysis.py

Answers the eight questions with definition / sample / result / limitations and
writes data/processed/reports/possession_analysis_<team>.md plus five figures
in data/processed/visualizations/. Requires the full league (for context values).
"""

from __future__ import annotations

import json
import logging

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402

from footnol.analytics.possession_analysis import SEQUENCE_FEATURES, answer_questions  # noqa: E402
from footnol.data.loader import StatsBombLoader  # noqa: E402
from footnol.paths import CONFIG_DIR, REPORTS_DIR, VISUALIZATION_DIR  # noqa: E402
from footnol.pipeline.season import SeasonStore  # noqa: E402
from footnol.visualization import possessions as pv  # noqa: E402
from footnol.visualization.pitch import save_figure  # noqa: E402


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    cfg = json.loads((CONFIG_DIR / "day1_matches.json").read_text())
    cid, sid, team = cfg["competition_id"], cfg["season_id"], cfg["team"]
    loader = StatsBombLoader(allow_download=False)
    meta = loader.matches(cid, sid)
    store = SeasonStore(cid, sid)
    done = {int(p.stem) for p in (store.root / "manifests").glob("*.json")}
    if not set(meta["match_id"]) <= done:
        raise SystemExit(f"league incomplete ({len(done & set(meta['match_id']))}/{len(meta)}): "
                         "run scripts/process_season.py --all-teams")
    poss = store.read_table("possessions")
    season = str(meta["season"].iloc[0])

    findings = answer_questions(poss, team)
    lines = [f"# {team} possession analysis, {meta['competition'].iloc[0]} {season} (generated)\n",
             f"Source: StatsBomb Open Data, competition {cid}, season {sid}; {len(meta)} matches processed, "
             f"{len(poss):,} possessions ({int((poss['team'] == team).sum()):,} {team}). Descriptive statistics only.\n"]
    for f in findings:
        lines += [f"## {f.question}\n", f"* **Definition:** {f.definition}", f"* **Sample:** {f.sample}",
                  f"* **Result:** {f.result}", f"* **Limitations:** {f.limitations}", ""]
        if "table" in f.values:
            t = f.values["table"]
            cols = ["with_shot", "with_shot_iqr", "without_shot", "without_shot_iqr"]
            lines += ["| feature | median (shot) | IQR (shot) | median (no shot) | IQR (no shot) |", "|---|---|---|---|---|",
                      *[f"| {i} | " + " | ".join(f"{t.loc[i, c]:.2f}" for c in cols) + " |" for i in t.index], ""]
    slug = team.lower().replace(" ", "_")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / f"possession_analysis_{slug}.md").write_text("\n".join(lines), encoding="utf-8")

    figs = {
        "possession_start_zones": pv.plot_start_zones(poss, team, season),
        "possession_duration": pv.plot_distribution(
            poss, team, "duration_s", np.arange(0, 125, 5), "possession duration (seconds, 5 s bins)",
            f"{team}: possession duration · {season}",
            "First to last non-administrative event of the chain, monotonic period clock"),
        "possession_pass_count": pv.plot_distribution(
            poss, team, "n_passes", np.arange(0, 22, 1), "passes in the possession (attempts by the possession team)",
            f"{team}: passes per possession · {season}", "Pass attempts by the possession team in the chain",
            discrete=True),
        "possession_progression": pv.plot_progression(poss, team, season),
        "attacking_sequences_shot_vs_no_shot": pv.plot_attacking_sequences(
            poss, team, season, ["n_passes", "duration_s", "n_players", "width_y", "start_x", "forward_pass_ratio"]),
    }
    for name, fig in figs.items():
        save_figure(fig, VISUALIZATION_DIR / f"{name}_{slug}.png")
    print("\n".join(lines))
    print("figures:", sorted(f"{n}_{slug}.png" for n in figs))
    assert set(SEQUENCE_FEATURES)  # keep import used for readers of this script


if __name__ == "__main__":
    main()
