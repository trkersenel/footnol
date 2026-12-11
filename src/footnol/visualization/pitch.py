"""Pitch coordinates and the first FOOTNOL pitch visualisations.

Coordinate convention (StatsBomb, verified in docs/DATASET_EXPLORATION.md)
-------------------------------------------------------------------------
* Pitch is 120 x 80 units; origin (0, 0) is the **top-left** corner and ``y``
  grows **downwards** (StatsBomb Events spec, Appendix 2).
* Every event is recorded from the perspective of the team performing it,
  **attacking left -> right** (towards x = 120). From that team's viewpoint,
  y = 0 is its **left** touchline.
* ``mplsoccer.Pitch(pitch_type="statsbomb")`` uses the same convention
  (inverted y-axis), so StatsBomb coordinates are plotted without conversion.

All plot functions return a Matplotlib ``Figure`` and never call ``plt.show``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches
import matplotlib.ticker
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from mplsoccer import Pitch, VerticalPitch

from footnol.analytics.basic_metrics import (
    SENDING_OFF_CARDS,
    is_completed_pass,
    is_on_target,
    match_events,
    pass_events,
    shot_events,
)
from footnol.data.loader import PITCH_LENGTH, PITCH_WIDTH, as_list

# ---- Palette (dataviz reference palette, light mode; validated: CVD ΔE 26.6) ----
SURFACE = "#ffffff"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
PITCH_LINES = "#c4c4c4"
SERIES_1 = "#257de0"  # blue: "success" identity (completed pass, goal, network)
SERIES_2 = "#f47230"  # orange: "other" identity (incomplete pass, non-goal shot)
SEQUENTIAL_BLUE = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
HEATMAP_CMAP = LinearSegmentedColormap.from_list("footnol_blue", SEQUENTIAL_BLUE)
ATTRIBUTION = "Data: Hudl StatsBomb Open Data"


# --------------------------------------------------------------------------- #
# Coordinate transforms
# --------------------------------------------------------------------------- #
def normalize_statsbomb(x, y):
    """StatsBomb (120 x 80) -> unit square (0..1, 0..1), keeping the top-left origin."""
    return np.asarray(x, dtype=float) / PITCH_LENGTH, np.asarray(y, dtype=float) / PITCH_WIDTH


def statsbomb_to_metres(x, y, length: float = 105.0, width: float = 68.0):
    """StatsBomb units -> metres on a ``length`` x ``width`` pitch (default 105 x 68).

    StatsBomb units are not metres: a 120 x 80 grid is stretched onto pitches
    of different real sizes. This is a linear rescaling and an approximation.
    """
    nx, ny = normalize_statsbomb(x, y)
    return nx * length, ny * width


def mirror_statsbomb(x, y):
    """Rotate 180 degrees: view an event from the *other* team's attacking direction.

    Both axes flip, so 'left' and 'right' remain correct for the new team.
    """
    return PITCH_LENGTH - np.asarray(x, dtype=float), PITCH_WIDTH - np.asarray(y, dtype=float)


def orientation_report(events: pd.DataFrame) -> pd.DataFrame:
    """Empirical checks of the coordinate convention, per team.

    If events are normalised to 'attacking left -> right', then for **both**
    teams shots sit at high x and goal kicks at low x. If y = 0 is each team's
    left, its left back's mean y is smaller than its right back's.
    """
    ev = match_events(events)
    shots = ev[ev["event_type"] == "Shot"]
    goal_kicks = ev[(ev["event_type"] == "Pass") & (ev["pass_type"] == "Goal Kick")]
    rows = []
    for team in sorted(ev["team"].dropna().unique()):
        t = ev[ev["team"] == team]
        lb = t.loc[t["position"] == "Left Back", "location_y"].mean()
        rb = t.loc[t["position"] == "Right Back", "location_y"].mean()
        s = shots[shots["team"] == team]
        gk = goal_kicks[goal_kicks["team"] == team]
        rows.append({
            "team": team,
            "shots": len(s),
            "median_shot_x": s["location_x"].median(),
            "share_shots_x_gt_60": (s["location_x"] > 60).mean() if len(s) else np.nan,
            "goal_kicks": len(gk),
            "median_goal_kick_x": gk["location_x"].median(),
            "left_back_mean_y": lb,
            "right_back_mean_y": rb,
        })
    report = pd.DataFrame(rows).set_index("team")
    report["attacks_left_to_right"] = (report["median_shot_x"] > 60) & (
        report["median_goal_kick_x"].isna() | (report["median_goal_kick_x"] < 60)
    )
    report["y0_is_teams_left"] = report["left_back_mean_y"] < report["right_back_mean_y"]
    return report


# --------------------------------------------------------------------------- #
# Figure helpers
# --------------------------------------------------------------------------- #
def _pitch(**kwargs) -> Pitch:
    options = {"pitch_color": SURFACE, "line_color": PITCH_LINES, "linewidth": 1.2, "line_zorder": 1}
    return Pitch(pitch_type="statsbomb", **(options | kwargs))


# Figure layout (figure coordinates): header band on top, pitch in the middle,
# a bottom band holding the direction arrow (left) and legend/colourbar (right),
# then the footer. Keeping every annotation in its own band avoids collisions.
LAYOUT = {"left": 0.03, "right": 0.97, "top": 0.87, "bottom": 0.12}
BAND_Y = 0.065


def _new_figure(pitch, figsize=(11, 8.4), right: float = LAYOUT["right"]):
    """Figure with the pitch axes placed at exact figure coordinates.

    (``pitch.draw(figsize=...)`` manages its own layout and ignores later
    ``subplots_adjust`` calls, so we create the axes ourselves.)
    """
    fig = plt.figure(figsize=figsize, facecolor=SURFACE)
    ax = fig.add_axes([LAYOUT["left"], LAYOUT["bottom"], right - LAYOUT["left"], LAYOUT["top"] - LAYOUT["bottom"]])
    pitch.draw(ax=ax)
    return fig, ax


def _display_names(lineups: pd.DataFrame | None) -> dict:
    """player_id -> short display name (nickname if StatsBomb provides one)."""
    if lineups is None or lineups.empty:
        return {}
    return lineups.set_index("player_id")["display_name"].to_dict()


def _header(fig: plt.Figure, title: str, subtitle: str) -> None:
    fig.text(0.03, 0.97, title, ha="left", va="top", fontsize=15, fontweight="bold", color=TEXT_PRIMARY)
    fig.text(0.03, 0.925, subtitle, ha="left", va="top", fontsize=10, color=TEXT_SECONDARY)


def _footer(fig: plt.Figure, note: str = "") -> None:
    text = f"{note}   ·   {ATTRIBUTION}" if note else ATTRIBUTION
    fig.text(0.03, 0.015, text, ha="left", va="bottom", fontsize=8, color=TEXT_SECONDARY)


def _direction_arrow(fig: plt.Figure, label: str = "attacking direction") -> None:
    """Arrow in the bottom band (figure coords), pointing the way the team attacks."""
    fig.add_artist(matplotlib.patches.FancyArrowPatch(
        (0.03, BAND_Y), (0.12, BAND_Y), transform=fig.transFigure, arrowstyle="-|>",
        mutation_scale=12, color=TEXT_SECONDARY, lw=1.2))
    fig.text(0.13, BAND_Y, label, ha="left", va="center", fontsize=9, color=TEXT_SECONDARY)


def _legend(fig: plt.Figure, handles) -> None:
    fig.legend(handles=handles, loc="center right", bbox_to_anchor=(0.97, BAND_Y), ncol=len(handles),
               frameon=False, fontsize=10, labelcolor=TEXT_PRIMARY, handlelength=2.2)


def save_figure(fig: plt.Figure, path: str | Path, dpi: int = 150) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor=SURFACE)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# 1. Pass map
# --------------------------------------------------------------------------- #
def plot_pass_map(events: pd.DataFrame, team: str, player: str | None = None,
                  title: str | None = None, open_play_only: bool = False) -> plt.Figure:
    """Pass start -> end for a team (or one player). Completed vs incomplete differ
    by colour *and* line style (solid vs dashed), so colour is never the only cue."""
    passes = pass_events(events, open_play_only=open_play_only)
    passes = passes[passes["team"] == team]
    if player is not None:
        passes = passes[passes["player"] == player]
    passes = passes.dropna(subset=["location_x", "location_y", "pass_end_x", "pass_end_y"])
    done = passes[is_completed_pass(passes)]
    failed = passes[~is_completed_pass(passes)]

    pitch = _pitch()
    fig, ax = _new_figure(pitch)
    lw = 1.6 if player else 1.0  # a whole team's ~400 passes need thinner lines
    pitch.lines(failed.location_x, failed.location_y, failed.pass_end_x, failed.pass_end_y, ax=ax,
                lw=lw, color=SERIES_2, alpha=0.8, linestyle=(0, (4, 2)), zorder=2)
    pitch.scatter(failed.pass_end_x, failed.pass_end_y, ax=ax, s=12, facecolor=SURFACE,
                  edgecolor=SERIES_2, lw=1, zorder=3)
    pitch.lines(done.location_x, done.location_y, done.pass_end_x, done.pass_end_y, ax=ax,
                lw=lw, color=SERIES_1, alpha=0.6, zorder=4)
    pitch.scatter(done.pass_end_x, done.pass_end_y, ax=ax, s=12, color=SERIES_1, zorder=5)
    _direction_arrow(fig)
    pct = 100 * len(done) / len(passes) if len(passes) else float("nan")
    _legend(fig, [
        Line2D([], [], color=SERIES_1, lw=2.2, marker="o", markersize=5, label=f"Completed ({len(done)})"),
        Line2D([], [], color=SERIES_2, lw=2.2, ls=(0, (4, 2)), marker="o", markersize=5,
               markerfacecolor=SURFACE, label=f"Incomplete ({len(failed)})"),
    ])
    who = player or team
    _header(fig, title or f"{who}: pass map",
            f"{len(passes)} passes, {pct:.1f}% completed"
            + (" · open play only" if open_play_only else " · incl. set pieces")
            + " · dot marks where the pass ended")
    _footer(fig, "Completed = StatsBomb pass with no outcome recorded")
    return fig


# --------------------------------------------------------------------------- #
# 2. Shot map
# --------------------------------------------------------------------------- #
def plot_shot_map(events: pd.DataFrame, team: str, title: str | None = None,
                  lineups: pd.DataFrame | None = None) -> plt.Figure:
    """Shots on the attacking half. Marker area ∝ StatsBomb xG; goals are filled
    blue circles, other shots hollow orange; goals are labelled with xG."""
    shots = shot_events(events)
    shots = shots[shots["team"] == team].dropna(subset=["location_x", "location_y"])
    goals = shots[shots["shot_outcome"] == "Goal"]
    others = shots[shots["shot_outcome"] != "Goal"]
    has_xg = shots["shot_xg"].notna().any()
    size = lambda s: 60 + 1400 * s["shot_xg"].fillna(0.05) if has_xg else 150  # noqa: E731

    pitch = VerticalPitch(pitch_type="statsbomb", half=True, pitch_color=SURFACE, line_color=PITCH_LINES,
                          linewidth=1.2, pad_bottom=0.5)
    fig, ax = _new_figure(pitch, figsize=(9, 8.6))
    pitch.scatter(others.location_x, others.location_y, s=size(others), ax=ax, facecolor="none",
                  edgecolor=SERIES_2, lw=1.8, zorder=3)
    pitch.scatter(goals.location_x, goals.location_y, s=size(goals), ax=ax, color=SERIES_1,
                  edgecolor=SURFACE, lw=2, zorder=4)
    # Goals are numbered inside their marker; the key sits in the empty deep half.
    key, names = [], _display_names(lineups)
    for i, g in enumerate(goals.sort_values(["period", "time_seconds"]).itertuples(), start=1):
        pitch.annotate(str(i), xy=(g.location_x, g.location_y), ax=ax, ha="center", va="center",
                       fontsize=8, fontweight="bold", color=SURFACE, zorder=5)
        xg = f" · xG {g.shot_xg:.2f}" if has_xg and pd.notna(g.shot_xg) else ""
        key.append(f"{i}   {names.get(g.player_id, g.player)} · {g.minute}'{xg}")
    if key:
        ax.text(0.04, 0.04, "Goals\n" + "\n".join(key), transform=ax.transAxes, ha="left", va="bottom",
                fontsize=9, color=TEXT_PRIMARY, linespacing=1.6, zorder=6)
    _legend(fig, [
        Line2D([], [], marker="o", ls="", markersize=10, color=SERIES_1, label=f"Goal ({len(goals)})"),
        Line2D([], [], marker="o", ls="", markersize=10, markerfacecolor="none", markeredgecolor=SERIES_2,
               markeredgewidth=1.8, label=f"No goal ({len(others)})"),
    ])
    on_target = int(is_on_target(shots).sum())
    xg_text = f" · xG {shots['shot_xg'].sum():.2f}" if has_xg else " · xG not available"
    _header(fig, title or f"{team}: shot map",
            f"{len(shots)} shots, {on_target} on target, {len(goals)} goals{xg_text} · marker area ∝ xG")
    _footer(fig, "xG = StatsBomb model · penalty shootouts excluded")
    return fig


# --------------------------------------------------------------------------- #
# 3. Event-location heatmap
# --------------------------------------------------------------------------- #
def plot_event_heatmap(events: pd.DataFrame, player: str, bins: tuple[int, int] = (12, 8),
                       title: str | None = None) -> plt.Figure:
    """Where a player's **on-ball events** happened (passes, carries, receipts,
    duels...). This is NOT continuous movement: off-ball running is invisible
    in event data. Use tracking data for true positional heatmaps."""
    ev = match_events(events)
    ev = ev[(ev["player"] == player)].dropna(subset=["location_x", "location_y"])
    pitch = _pitch(line_zorder=2)
    fig, ax = _new_figure(pitch)
    stats = pitch.bin_statistic(ev.location_x, ev.location_y, statistic="count", bins=bins, normalize=True)
    mesh = pitch.heatmap(stats, ax=ax, cmap=HEATMAP_CMAP, edgecolor=SURFACE, lw=1.5, zorder=1)
    pitch.scatter(ev.location_x, ev.location_y, ax=ax, s=6, color=TEXT_PRIMARY, alpha=0.25, zorder=3)
    _direction_arrow(fig)
    cax = fig.add_axes([0.64, BAND_Y - 0.008, 0.33, 0.016])
    cb = fig.colorbar(mesh, cax=cax, orientation="horizontal")
    cax.set_title("share of the player's located events per zone", fontsize=9, color=TEXT_SECONDARY,
                  loc="left", pad=3)
    cb.ax.tick_params(labelsize=8, colors=TEXT_SECONDARY, length=2)
    cb.ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1, decimals=0))
    cb.outline.set_visible(False)
    team = ev["team"].iloc[0] if len(ev) else ""
    _header(fig, title or f"{player}: event-location heatmap",
            f"{team} · {len(ev)} on-ball events with a location · {bins[0]}x{bins[1]} zones · dots = individual events")
    _footer(fig, "Event locations only, not continuous movement tracking")
    return fig


def plot_tracking_heatmap(x, y, title: str, subtitle: str, bins: tuple[int, int] = (21, 14),
                          pitch_length: float = 105.0, pitch_width: float = 68.0,
                          source: str = "Data: Metrica Sports sample data") -> plt.Figure:
    """Continuous-position heatmap from tracking data (Metrica 0-1 coordinates,
    top-left origin). Colour = share of tracked time spent in each zone."""
    pitch = Pitch(pitch_type="metricasports", pitch_length=pitch_length, pitch_width=pitch_width,
                  pitch_color=SURFACE, line_color=PITCH_LINES, linewidth=1.2, line_zorder=2)
    fig, ax = _new_figure(pitch)
    stats = pitch.bin_statistic(np.asarray(x), np.asarray(y), statistic="count", bins=bins, normalize=True)
    mesh = pitch.heatmap(stats, ax=ax, cmap=HEATMAP_CMAP, edgecolor=SURFACE, lw=0.8, zorder=1)
    _direction_arrow(fig)
    cax = fig.add_axes([0.64, BAND_Y - 0.008, 0.33, 0.016])
    cb = fig.colorbar(mesh, cax=cax, orientation="horizontal")
    cax.set_title(f"share of tracked time per zone (~{pitch_length / bins[0]:.0f} m x {pitch_width / bins[1]:.0f} m)",
                  fontsize=9, color=TEXT_SECONDARY, loc="left", pad=3)
    cb.ax.tick_params(labelsize=8, colors=TEXT_SECONDARY, length=2)
    cb.ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1, decimals=1))
    cb.outline.set_visible(False)
    _header(fig, title, subtitle)
    fig.text(0.03, 0.015, f"Continuous positions at 25 Hz, second half rotated so the team always attacks left→right"
             f"   ·   {source}", ha="left", va="bottom", fontsize=8, color=TEXT_SECONDARY)
    return fig


# --------------------------------------------------------------------------- #
# 4. Passing network
# --------------------------------------------------------------------------- #
@dataclass
class PassingNetwork:
    nodes: pd.DataFrame   # player_id, player, x, y, passes_made, passes_received, involvement
    edges: pd.DataFrame   # player_a, player_b, passes (both directions summed)
    window_end: str       # human-readable description of when the window closes
    n_passes: int         # completed passes inside the window


def passing_network(events: pd.DataFrame, team: str, min_passes: int = 3) -> PassingNetwork:
    """Build a passing network for ``team``'s starting XI.

    Construction:
    1. **Window**: from kick-off until the team's first change of personnel
       (substitution, red/second-yellow card or permanent 'Player Off'), so every
       node represents a player who was on the pitch for the whole window.
    2. **Passes**: completed passes (no outcome) between two teammates, periods 1-4.
    3. **Node position**: mean of the player's pass *start* locations and of the
       *end* locations of passes he received.
    4. **Edges**: undirected pair counts (A->B plus B->A); pairs below
       ``min_passes`` are hidden to reduce clutter.
    """
    ev = match_events(events).sort_values(["period", "index"])
    t = ev[ev["team"] == team]
    change = t[(t["event_type"] == "Substitution") | t["card"].isin(SENDING_OFF_CARDS)
               | ((t["event_type"] == "Player Off") & t["player_off_permanent"])]
    if len(change):
        first = change.iloc[0]
        end_index = first["index"]
        window_end = f"{first['event_type'] if pd.isna(first['card']) else first['card']} at {first['minute']}'"
    else:
        end_index = ev["index"].max() + 1
        window_end = "full match (no change of personnel)"
    passes = t[(t["event_type"] == "Pass") & is_completed_pass(t) & t["pass_recipient_id"].notna()
               & (t["index"] < end_index)]

    starts = passes[["player_id", "player", "location_x", "location_y"]].rename(
        columns={"location_x": "x", "location_y": "y"})
    ends = passes[["pass_recipient_id", "pass_recipient", "pass_end_x", "pass_end_y"]].rename(
        columns={"pass_recipient_id": "player_id", "pass_recipient": "player", "pass_end_x": "x", "pass_end_y": "y"})
    locs = pd.concat([starts, ends])
    nodes = locs.groupby("player_id").agg(player=("player", "first"), x=("x", "mean"), y=("y", "mean"))
    nodes["passes_made"] = passes.groupby("player_id").size()
    nodes["passes_received"] = passes.groupby("pass_recipient_id").size()
    nodes = nodes.fillna({"passes_made": 0, "passes_received": 0})
    nodes["involvement"] = nodes["passes_made"] + nodes["passes_received"]

    a = passes[["player_id", "pass_recipient_id"]].min(axis=1)
    b = passes[["player_id", "pass_recipient_id"]].max(axis=1)
    edges = pd.DataFrame({"player_a": a, "player_b": b}).value_counts().rename("passes").reset_index()
    edges = edges[edges["passes"] >= min_passes].reset_index(drop=True)
    return PassingNetwork(nodes.reset_index(), edges, window_end, len(passes))


def plot_passing_network(events: pd.DataFrame, team: str, lineups: pd.DataFrame | None = None,
                         min_passes: int = 3, title: str | None = None) -> plt.Figure:
    net = passing_network(events, team, min_passes=min_passes)
    nodes = net.nodes.set_index("player_id")
    # Shirt numbers inside nodes + a key, because names of nearby midfielders collide.
    shirts, names = {}, _display_names(lineups)
    for row in events[(events["event_type"] == "Starting XI") & (events["team"] == team)].itertuples():
        shirts.update({p["player_id"]: p["jersey_number"] for p in (as_list(row.tactics_lineup))})
    nodes["shirt"] = [shirts.get(pid, "") for pid in nodes.index]
    nodes["name"] = [names.get(pid, str(p).split()[-1]) for pid, p in nodes["player"].items()]

    pitch = _pitch()
    fig, ax = _new_figure(pitch, figsize=(12.5, 8.0), right=0.79)  # room on the right for the key
    max_edge = net.edges["passes"].max() if len(net.edges) else 1
    for e in net.edges.sort_values("passes").itertuples():
        a, b = nodes.loc[e.player_a], nodes.loc[e.player_b]
        w = e.passes / max_edge
        pitch.lines(a.x, a.y, b.x, b.y, ax=ax, lw=0.8 + 7 * w, color=SERIES_1, alpha=0.2 + 0.6 * w, zorder=2)
    max_inv = nodes["involvement"].max() if len(nodes) else 1
    pitch.scatter(nodes.x, nodes.y, s=300 + 1300 * nodes["involvement"] / max_inv, ax=ax,
                  color=SERIES_1, edgecolor=SURFACE, lw=2, zorder=3)
    for _, n in nodes.iterrows():
        pitch.annotate(str(n.shirt), xy=(n.x, n.y), ax=ax, ha="center", va="center", fontsize=9,
                       fontweight="bold", color=SURFACE, zorder=4)
    key = nodes.sort_values("shirt", key=lambda s: pd.to_numeric(s, errors="coerce"))
    fig.text(0.815, 0.86, "Players", ha="left", va="top", fontsize=10, fontweight="bold", color=TEXT_PRIMARY)
    fig.text(0.815, 0.83, "\n".join(f"{int(r.shirt):>2}  {r['name']}  ({int(r.involvement)})"
                                    if r.shirt != "" else r["name"] for _, r in key.iterrows()),
             ha="left", va="top", fontsize=9, color=TEXT_PRIMARY, linespacing=1.7)
    fig.text(0.815, 0.40, "(n) = passes made\n+ received in window", ha="left", va="top", fontsize=8,
             color=TEXT_SECONDARY)
    _direction_arrow(fig)
    _header(fig, title or f"{team}: passing network",
            f"{net.n_passes} completed passes from kick-off until the first change ({net.window_end}) · "
            f"lines: pairs with ≥{min_passes} passes")
    _footer(fig, "Node = mean location of passes made and received · size ∝ involvement · width ∝ passes")
    return fig


# --------------------------------------------------------------------------- #
# Attribution
# --------------------------------------------------------------------------- #
STATSBOMB_LOGO_URL = (
    "https://raw.githubusercontent.com/hudl/open-data/master/img/SB%20-%20Icon%20Lockup%20-%20Colour%20positive.png"
)


def statsbomb_logo_path() -> Path:
    """Local copy of the StatsBomb logo (downloaded once from the open-data repo, git-ignored)."""
    from footnol.data.download import download_file
    from footnol.paths import STATSBOMB_RAW_DIR

    path = STATSBOMB_RAW_DIR / "img" / "statsbomb_logo.png"
    if not path.exists():
        download_file(STATSBOMB_LOGO_URL, path)
    return path


def add_logo(fig: plt.Figure, logo_path: str | Path, width: float = 0.11) -> plt.Figure:
    """Place a logo in the bottom-right corner, on the footer line (clear of titles and legends).

    StatsBomb's open-data terms ask publications to name StatsBomb as the source
    *and* use its logo, so every published StatsBomb figure should get this.
    """
    img = plt.imread(str(logo_path))
    fig_w, fig_h = fig.get_size_inches()
    height = width * (img.shape[0] / img.shape[1]) * fig_w / fig_h
    ax = fig.add_axes([0.97 - width, 0.008, width, height])
    ax.imshow(img)
    ax.axis("off")
    return fig
