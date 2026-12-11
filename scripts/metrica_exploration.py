"""Explore Metrica Sports sample tracking data (Sample Game 1). Exploration only.

    python scripts/metrica_exploration.py

Downloads ~66 MB once (two tracking CSVs + events) into data/raw/metrica/ and
writes data/processed/reports/metrica_summary.md plus one tracking heatmap.
Nothing here touches StatsBomb data: the sources are unrelated matches.
"""

from __future__ import annotations

import logging

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from footnol.data import metrica as M  # noqa: E402
from footnol.paths import REPORTS_DIR, VISUALIZATION_DIR  # noqa: E402
from footnol.visualization.pitch import plot_tracking_heatmap, save_figure  # noqa: E402

logger = logging.getLogger("metrica_exploration")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    paths = M.fetch_sample_game(1)
    home, away = M.read_tracking(paths["home"]), M.read_tracking(paths["away"])
    events = M.read_events(paths["events"])

    dt = home["time_s"].diff().median()
    tracked = {p: int(home[f"{p}_x"].notna().sum()) for p in M.player_columns(home)}
    full_match = [p for p, n in tracked.items() if n == len(home)]
    gk = M.goalkeeper(home)

    # Player choice (documented rule): among Home outfield players tracked for every
    # frame, the one who is the source ("From") of the most Home events.
    involvement = events[events["team"] == "Home"]["from"].value_counts()
    involvement.index = "Home_" + involvement.index.str.removeprefix("Player")
    candidates = [p for p in full_match if p != gk]
    player = max(candidates, key=lambda p: involvement.get(p, 0))

    # Sync check: event start frame -> tracked ball position at that frame.
    e = events[(events["start_frame"] > 0) & events["start_x"].notna()]
    ball = home.loc[e["start_frame"], ["ball_x", "ball_y"]].to_numpy()
    dist = np.hypot((e["start_x"].to_numpy() - ball[:, 0]) * M.PITCH_LENGTH_M,
                    (e["start_y"].to_numpy() - ball[:, 1]) * M.PITCH_WIDTH_M)

    norm = M.normalise_direction(home)
    in_play = norm["ball_x"].notna()
    shape = M.team_shape(norm[in_play], exclude=(gk,))
    shape_summary = shape.groupby("period")[["length_m", "width_m"]].median().round(1)

    xy_cols = [c for c in home.columns if c.endswith(("_x", "_y"))]
    lines = [
        "# Metrica Sample Game 1: tracking exploration (generated)\n",
        f"- Frames: {len(home):,} per team file; frame interval {dt:.2f} s ({1 / dt:.0f} Hz)",
        f"- Duration: " + ", ".join(f"P{int(k)} {v / 60:.1f} min" for k, v in
                                     home.groupby("period")["time_s"].agg(lambda s: s.max() - s.min()).items()),
        f"- Home and away files share identical frames: {home.index.equals(away.index)}",
        f"- Players per team file: {len(M.player_columns(home))} (anonymised as Player<N>; no names, no positions)",
        f"- Home frames tracked per player: {tracked}",
        f"- Ball position missing in {home['ball_x'].isna().mean():.1%} of frames",
        f"- Coordinate range (players + ball): {np.nanmin(home[xy_cols].to_numpy()):.3f} to "
        f"{np.nanmax(home[xy_cols].to_numpy()):.3f} (slightly outside [0, 1] = off the pitch)",
        f"- Home attacks left->right: P1 {M.attacks_left_to_right(home, 1)}, P2 {M.attacks_left_to_right(home, 2)}",
        f"- Inferred goalkeepers: home {gk}, away {M.goalkeeper(away)}",
        f"- Events: {len(events):,}; types {events['type'].value_counts().to_dict()}",
        f"- Event `start_time_s` == `start_frame` / 25 for all located events: "
        f"{np.allclose(e['start_time_s'], e['start_frame'] / 25, atol=1e-3)}",
        f"- Event start vs tracked ball at that frame: median {np.nanmedian(dist):.2f} m, "
        f"90th pct {np.nanpercentile(dist, 90):.2f} m (n={int(np.isfinite(dist).sum())})",
        "",
        f"## Home team shape (outfield, ball in play, median per frame)\n",
        "| period | length_m | width_m |\n|---|---|---|",
        *[f"| {int(p)} | {r.length_m} | {r.width_m} |" for p, r in shape_summary.iterrows()],
        "",
        f"## Heatmap player\n",
        f"{player}: tracked all {len(home):,} frames and is the source of {int(involvement.get(player, 0))} Home events "
        f"(most among full-match outfield players).",
    ]
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "metrica_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    jersey = player.split("_")[1]
    fig = plot_tracking_heatmap(
        norm[f"{player}_x"].dropna(), norm[f"{player}_y"].dropna(),
        title=f"Metrica Sample Game 1 · Home player {jersey}: tracking heatmap",
        subtitle=f"{int(norm[f'{player}_x'].notna().sum()):,} tracked frames (25 Hz) · both halves, "
                 "all game states · anonymised sample data, unrelated to the StatsBomb matches",
    )
    out = save_figure(fig, VISUALIZATION_DIR / f"tracking_heatmap_metrica_game1_home_{jersey}.png")
    logger.info("Wrote %s", out)


if __name__ == "__main__":
    main()
