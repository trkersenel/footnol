"""Figures for possession-sequence analysis (team vs league context).

Same conventions as ``visualization.pitch``: validated palette (team = blue,
league reference = grey outline), titles with sample sizes, text attribution
and the StatsBomb logo on every figure.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from footnol.analytics.possession_analysis import THIRD_ORDER, add_derived, progression_matrix
from footnol.analytics.possessions import CHANNELS, X_EDGES, Y_EDGES
from footnol.visualization.pitch import (
    HEATMAP_CMAP,
    PITCH_LINES,
    SERIES_1,
    SURFACE,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    _pitch,
    add_logo,
    statsbomb_logo_path,
)

LEAGUE_GREY = "#8c8c8c"
FOOTER = "Data: Hudl StatsBomb Open Data"


def _finish(fig: plt.Figure, title: str, subtitle: str, note: str, logo: bool = True) -> plt.Figure:
    fig.text(0.03, 0.97, title, ha="left", va="top", fontsize=14, fontweight="bold", color=TEXT_PRIMARY)
    fig.text(0.03, 0.925, subtitle, ha="left", va="top", fontsize=9.5, color=TEXT_SECONDARY)
    fig.text(0.03, 0.015, f"{note}   ·   {FOOTER}", ha="left", va="bottom", fontsize=7.5, color=TEXT_SECONDARY)
    if logo:
        add_logo(fig, statsbomb_logo_path(), width=0.11)
    return fig


def _style_axes(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(PITCH_LINES)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    ax.grid(axis="y", color="#ececec", lw=0.8)
    ax.set_axisbelow(True)


def plot_start_zones(possessions: pd.DataFrame, team: str, season: str) -> plt.Figure:
    """3 x 3 pitch grid: share of the team's possessions starting in each zone (league share in brackets)."""
    team_p = possessions[possessions["team"] == team]
    share = team_p["start_zone"].value_counts(normalize=True) * 100
    league = possessions["start_zone"].value_counts(normalize=True) * 100
    pitch = _pitch(line_zorder=2)
    fig = plt.figure(figsize=(11, 8.4), facecolor=SURFACE)
    ax = fig.add_axes([0.03, 0.12, 0.94, 0.75])
    pitch.draw(ax=ax)
    xs, ys = (0, *X_EDGES, 120), (0, *Y_EDGES, 80)
    vmax = share.max()
    for i, third in enumerate(THIRD_ORDER):
        for j, channel in enumerate(CHANNELS):
            z = f"{third}_{channel}"
            v = share.get(z, 0.0)
            ax.add_patch(plt.Rectangle((xs[i], ys[j]), xs[i + 1] - xs[i], ys[j + 1] - ys[j],
                                       color=HEATMAP_CMAP(0.15 + 0.85 * v / vmax), zorder=1, lw=0))
            ink = SURFACE if v / vmax > 0.55 else TEXT_PRIMARY
            cx, cy = (xs[i] + xs[i + 1]) / 2, (ys[j] + ys[j + 1]) / 2
            ax.text(cx, cy - 2, f"{v:.1f}%", ha="center", va="center", fontsize=15, fontweight="bold", color=ink, zorder=3)
            ax.text(cx, cy + 4.5, f"league {league.get(z, 0):.1f}%", ha="center", va="center", fontsize=9, color=ink, zorder=3)
    for x in X_EDGES:
        ax.axvline(x, color=SURFACE, lw=3, zorder=2)
    for y in Y_EDGES:
        ax.axhline(y, color=SURFACE, lw=3, zorder=2)
    for i, third in enumerate(THIRD_ORDER):
        ax.text((xs[i] + xs[i + 1]) / 2, -2.2, third.replace("_", " "), ha="center", va="bottom", fontsize=9.5,
                color=TEXT_SECONDARY)
    fig.add_artist(plt.matplotlib.patches.FancyArrowPatch((0.03, 0.065), (0.12, 0.065), transform=fig.transFigure,
                                                          arrowstyle="-|>", mutation_scale=12, color=TEXT_SECONDARY))
    fig.text(0.13, 0.065, "attacking direction (y = team's left at the top)", va="center", fontsize=9,
             color=TEXT_SECONDARY)
    return _finish(fig, f"{team}: where possessions start · {season}",
                   f"n = {len(team_p):,} {team} possessions in {team_p['match_id'].nunique()} matches · "
                   f"league reference: n = {len(possessions):,} possessions, 380 matches",
                   "Zone of the first on-ball event; thirds at x = 40 / 80, channels at y = 26.7 / 53.3 (StatsBomb 120 x 80)")


def plot_distribution(possessions: pd.DataFrame, team: str, column: str, bins: np.ndarray, xlabel: str,
                      title: str, note: str, discrete: bool = False) -> plt.Figure:
    """Histogram (% of possessions) for the team, with the league distribution as a grey outline."""
    team_v = possessions.loc[possessions["team"] == team, column].dropna()
    league_v = possessions[column].dropna()
    clip = bins[-1] - (1 if discrete else 1e-9)
    t_counts, _ = np.histogram(np.minimum(team_v, clip), bins=bins)
    l_counts, _ = np.histogram(np.minimum(league_v, clip), bins=bins)
    t_pct, l_pct = 100 * t_counts / len(team_v), 100 * l_counts / len(league_v)
    fig, ax = plt.subplots(figsize=(10, 6.2), facecolor=SURFACE)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.83, bottom=0.17)
    widths = np.diff(bins)
    ax.bar(bins[:-1], t_pct, width=widths * 0.9, align="edge", color=SERIES_1, zorder=2)
    ax.stairs(l_pct, bins, color=LEAGUE_GREY, lw=1.8, zorder=3)
    med_x = team_v.median() + (0.5 if discrete else 0.0)  # discrete values sit in the middle of their bar
    ax.axvline(med_x, color=TEXT_PRIMARY, lw=1, ls=(0, (3, 2)), zorder=4)
    ax.text(med_x, ax.get_ylim()[1] * 0.97, f"  {team} median {team_v.median():g}", va="top",
            fontsize=9, color=TEXT_PRIMARY)
    if discrete:
        ticks = [int(b) for b in bins[:-1] if int(b) % 2 == 0]
        ax.set_xticks([t + 0.5 for t in ticks],
                      [f"{t}+" if t == int(bins[-2]) else str(t) for t in ticks])
    _style_axes(ax)
    ax.set_xlabel(xlabel, fontsize=10, color=TEXT_PRIMARY)
    ax.set_ylabel("% of possessions", fontsize=10, color=TEXT_PRIMARY)
    ax.set_xlim(bins[0], bins[-1])
    ax.legend(handles=[Patch(color=SERIES_1, label=f"{team} (n = {len(team_v):,})"),
                       Line2D([], [], color=LEAGUE_GREY, lw=1.8, label=f"League (n = {len(league_v):,})")],
              frameon=False, fontsize=9.5, loc="upper right", labelcolor=TEXT_PRIMARY)
    return _finish(fig, title, f"Share of possessions per bin · last bin includes everything ≥ {bins[-2]:g}", note)


def plot_progression(possessions: pd.DataFrame, team: str, season: str) -> plt.Figure:
    """Start third (rows) x furthest third reached (columns), row %, with n and shot share per start third."""
    team_p = possessions[possessions["team"] == team]
    m = progression_matrix(team_p)
    lm = progression_matrix(possessions)
    fig, ax = plt.subplots(figsize=(11, 6.4), facecolor=SURFACE)
    fig.subplots_adjust(left=0.18, right=0.7, top=0.8, bottom=0.17)
    vals = m[THIRD_ORDER].to_numpy(float)
    ax.imshow(vals, cmap=HEATMAP_CMAP, vmin=0, vmax=100, aspect="auto")
    for i in range(3):
        for j in range(3):
            v = vals[i, j]
            ink = SURFACE if v > 55 else TEXT_PRIMARY
            ax.text(j, i - 0.08, f"{v:.1f}%", ha="center", va="center", fontsize=14, fontweight="bold", color=ink)
            ax.text(j, i + 0.22, f"league {lm[THIRD_ORDER].iloc[i, j]:.1f}%", ha="center", va="center", fontsize=8.5,
                    color=ink)
        ax.text(3.05, i, f"n = {int(m['n'].iloc[i]):,}\nshot {m['shot_pct'].iloc[i]:.1f}% (lg {lm['shot_pct'].iloc[i]:.1f}%)",
                ha="left", va="center", fontsize=9, color=TEXT_PRIMARY, transform=ax.transData, clip_on=False)
    labels = [t.replace("_", " ") for t in THIRD_ORDER]
    ax.set_xticks(range(3), labels, color=TEXT_PRIMARY, fontsize=9.5)
    ax.set_yticks(range(3), labels, color=TEXT_PRIMARY, fontsize=9.5)
    ax.set_xlabel("furthest third reached by the ball path", fontsize=10, color=TEXT_PRIMARY)
    ax.set_ylabel("third where the possession started", fontsize=10, color=TEXT_PRIMARY)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    return _finish(fig, f"{team}: how far possessions progress · {season}",
                   f"Row % by start third · n = {len(team_p):,} possessions, {team_p['match_id'].nunique()} matches · "
                   f"league reference n = {len(possessions):,}",
                   "Ball path = own event locations + completed-pass ends + carry ends; attacking third = x ≥ 80")


def plot_attacking_sequences(possessions: pd.DataFrame, team: str, season: str, features: list[str]) -> plt.Figure:
    """Median (dot) and interquartile range (bar) of features for attacking sequences with vs without a shot."""
    p = add_derived(possessions[(possessions["team"] == team) & possessions["reached_attacking_third"]])
    groups = (("with a shot", p[p["has_shot"]], SERIES_1), ("without a shot", p[~p["has_shot"]], LEAGUE_GREY))
    fig, axes = plt.subplots(1, len(features), figsize=(12, 5.2), facecolor=SURFACE)
    fig.subplots_adjust(left=0.05, right=0.98, top=0.76, bottom=0.2, wspace=0.55)
    for ax, feat in zip(axes, features, strict=True):
        for k, (_label, grp, color) in enumerate(groups):
            v = grp[feat].dropna()
            q1, med, q3 = v.quantile([.25, .5, .75])
            ax.plot([k, k], [q1, q3], color=color, lw=6, solid_capstyle="round", alpha=0.45)
            ax.plot(k, med, "o", color=color, ms=9)
            ax.text(k + 0.12, med, f"{med:.2f}" if abs(med) < 1 else f"{med:.1f}", va="center", fontsize=8.5,
                    color=TEXT_PRIMARY)
        ax.set_xlim(-0.6, 1.8)
        ax.set_xticks([0, 1], ["shot", "no shot"], fontsize=8.5, color=TEXT_PRIMARY)
        ax.set_title(feat.replace("_", " "), fontsize=9.5, color=TEXT_PRIMARY)
        _style_axes(ax)
    n_s, n_ns = int(p["has_shot"].sum()), int((~p["has_shot"]).sum())
    return _finish(fig, f"{team}: attacking sequences with vs without a shot · {season}",
                   f"Possessions reaching the attacking third: n = {n_s:,} with a shot, n = {n_ns:,} without · "
                   "dot = median, bar = interquartile range",
                   "Descriptive comparison, not causal; max x is partly the outcome itself (shots happen near goal)")
