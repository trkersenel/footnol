"""Figures for the Day 5 directness analysis: one measure per axis, intervals on every estimate,
sample sizes in subtitles, text labels so colour never carries identity alone."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from footnol.visualization.clusters import CLUSTER_COLORS, _wrap
from footnol.visualization.pitch import SURFACE, TEXT_PRIMARY, TEXT_SECONDARY
from footnol.visualization.possessions import LEAGUE_GREY, _finish, _style_axes

RAW, ADJ = LEAGUE_GREY, CLUSTER_COLORS[0]


def plot_team_effects(raw: pd.DataFrame, adj: pd.DataFrame, highlight: str, n_poss: int, n_matches: int,
                      outcome_label: str) -> plt.Figure:
    """Forest plot: every team's raw and context-adjusted effect (difference from the average team)."""
    order = adj.sort_values("estimate").index
    fig = plt.figure(figsize=(11, 9.5), facecolor=SURFACE)
    ax = fig.add_axes([0.2, 0.09, 0.76, 0.75])
    _style_axes(ax)
    ax.grid(axis="y", visible=False)
    y = np.arange(len(order))
    for off, tab, col, lab in ((-0.17, raw, RAW, "raw (team only)"), (0.17, adj, ADJ, "adjusted for context")):
        t = tab.loc[order]
        ax.errorbar(t["estimate"], y + off, xerr=[t["estimate"] - t["lo"], t["hi"] - t["estimate"]], fmt="o",
                    ms=5, lw=1.4, capsize=2, color=col, label=lab)
    ax.axvline(0, color=TEXT_SECONDARY, lw=1)
    ax.set_yticks(y, [f"{t}  ◀" if t == highlight else t for t in order], fontsize=9)
    for tick in ax.get_yticklabels():
        if tick.get_text().startswith(highlight):
            tick.set_fontweight("bold")
    ax.set_xlabel(f"difference from the average team in {outcome_label} (95% match-bootstrap interval)",
                  fontsize=9, color=TEXT_SECONDARY)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    return _finish(fig, f"Team differences in open-play {outcome_label}",
                   _wrap(fig, f"{n_poss:,} open-play possessions, {n_matches} matches · adjusted = opponent, game "
                         "state, 15-minute window, home/away and numbers on the pitch held fixed · teams sorted "
                         "by adjusted effect"),
                   "Effects are relative to the average team, not a ranking of quality")


def plot_sensitivity(table: pd.DataFrame, team: str) -> plt.Figure:
    """Team's adjusted effect (possession-SD units) under each pre-registered variant."""
    t = table.iloc[::-1]
    fig = plt.figure(figsize=(11, 1.6 + 0.42 * len(t)), facecolor=SURFACE)
    ax = fig.add_axes([0.3, 0.14, 0.45, 0.68])
    _style_axes(ax)
    ax.grid(axis="y", visible=False)
    y = np.arange(len(t))
    ax.errorbar(t["effect_sd"], y, xerr=[t["effect_sd"] - t["lo_sd"], t["hi_sd"] - t["effect_sd"]], fmt="o",
                ms=6, color=ADJ, capsize=3, lw=1.5)
    ax.axvline(0, color=TEXT_SECONDARY, lw=1)
    ax.set_yticks(y, t.index, fontsize=8.5)
    ax.set_xlabel(f"{team} effect, SD of the possession-level outcome", fontsize=8.5, color=TEXT_SECONDARY)
    for yi, r in zip(y, t.itertuples(), strict=True):
        ax.text(1.03, yi, f"r = {r.r_with_primary:.2f}", transform=ax.get_yaxis_transform(), va="center",
                fontsize=8, color=TEXT_PRIMARY)
    ax.text(1.03, len(t) - 0.2, "team effects vs primary", transform=ax.get_yaxis_transform(), fontsize=7.5,
            color=TEXT_SECONDARY)
    return _finish(fig, f"Sensitivity: {team}'s adjusted directness under the pre-registered variants",
                   _wrap(fig, "Training matches · 95% match-bootstrap intervals · r = correlation of the 20 team "
                         "effects with the primary analysis"), "Variants fixed before any team result was seen")


def plot_context_breakdown(table: pd.DataFrame, team: str, outcome_label: str) -> plt.Figure:
    """Raw mean outcome of the team and of the rest of the league within each context level."""
    fig = plt.figure(figsize=(11, 1.8 + 0.42 * len(table)), facecolor=SURFACE)
    ax = fig.add_axes([0.22, 0.14, 0.6, 0.68])
    _style_axes(ax)
    ax.grid(axis="y", visible=False)
    t = table.iloc[::-1]
    y = np.arange(len(t))
    for off, pre, col, lab in ((0.15, "team", ADJ, team), (-0.15, "others", RAW, "other 19 teams")):
        ax.errorbar(t[f"{pre}_mean"], y + off, xerr=[t[f"{pre}_mean"] - t[f"{pre}_lo"], t[f"{pre}_hi"] - t[f"{pre}_mean"]],
                    fmt="o", ms=5, color=col, capsize=2, lw=1.3, label=lab)
    ax.set_yticks(y, [f"{a}: {b}" for a, b in t.index], fontsize=8.5)
    for yi, r in zip(y, t.itertuples(), strict=True):
        ax.text(1.02, yi, f"n = {int(r.team_n)}", transform=ax.get_yaxis_transform(), va="center", fontsize=7.5,
                color=TEXT_SECONDARY)
    ax.set_xlabel(f"mean {outcome_label} (95% match-bootstrap interval)", fontsize=8.5, color=TEXT_SECONDARY)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    return _finish(fig, f"{team} vs the rest of the league, by context (raw means)",
                   "All 380 matches, descriptive (after the confirmatory test) · n = team possessions",
                   "Raw means: other context terms are not held fixed here")


def plot_match_distribution(team_match: pd.DataFrame, team: str, outcome_label: str) -> plt.Figure:
    """Each team's per-match mean outcome: spread within teams vs differences between teams."""
    med = team_match.groupby("team")["value"].median().sort_values()
    fig = plt.figure(figsize=(11, 9), facecolor=SURFACE)
    ax = fig.add_axes([0.2, 0.09, 0.76, 0.75])
    _style_axes(ax)
    ax.grid(axis="y", visible=False)
    rng = np.random.default_rng(0)
    for i, t in enumerate(med.index):
        v = team_match.loc[team_match["team"] == t, "value"].to_numpy()
        col = ADJ if t == team else LEAGUE_GREY
        ax.scatter(v, i + rng.uniform(-0.18, 0.18, len(v)), s=12, color=col, alpha=0.7, lw=0)
        ax.plot([np.quantile(v, 0.25), np.quantile(v, 0.75)], [i, i], color=TEXT_PRIMARY, lw=2.5)
        ax.scatter([np.median(v)], [i], marker="|", s=200, color=TEXT_PRIMARY, zorder=4)
    ax.set_yticks(range(len(med)), med.index, fontsize=9)
    ax.set_xlabel(f"match mean of {outcome_label} (one dot per team-match; bar = middle 50%, tick = median)",
                  fontsize=8.5, color=TEXT_SECONDARY)
    return _finish(fig, f"Match-to-match variation in open-play {outcome_label}",
                   f"All 380 matches, 760 team-matches, raw · {team} highlighted",
                   "Compare the spread within each team with the differences between team medians")
