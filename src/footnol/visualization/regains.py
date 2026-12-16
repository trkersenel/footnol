"""Figures for the Day 6 regain analysis. Every figure states units and sample sizes; small groups are
marked rather than compared; colour never carries identity alone."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from footnol.analytics.possessions import X_EDGES
from footnol.visualization.clusters import CLUSTER_COLORS, DIVERGING, _wrap
from footnol.visualization.pitch import HEATMAP_CMAP, PITCH_LINES, SURFACE, TEXT_PRIMARY, TEXT_SECONDARY, _pitch
from footnol.visualization.possessions import LEAGUE_GREY, _finish, _style_axes

NO_DATA = "#e4e4e4"

TYPE_LABELS = {"interception": "Interception", "tackle_duel": "Tackle / duel won", "opponent_error":
               "Opponent miscontrol / dispossessed", "ball_recovery": "Ball recovery", "goalkeeper": "Goalkeeper",
               "same_team": "Same team (no regain)", "loose_ball_other": "Other loose ball", "unknown": "Unknown",
               "restart": "Restart"}


def plot_regain_heatmap(df: pd.DataFrame, title: str, subtitle: str) -> plt.Figure:
    """Share of regains per 12 x 8 bin, regain location in the regaining team's frame."""
    pitch = _pitch(line_zorder=2, line_color=PITCH_LINES)
    fig = plt.figure(figsize=(10, 7.6), facecolor=SURFACE)
    ax = fig.add_axes([0.05, 0.1, 0.8, 0.68])
    pitch.draw(ax=ax)
    stat = pitch.bin_statistic(df["regain_x"], df["regain_y"], statistic="count", bins=(12, 8), normalize=True)
    mesh = pitch.heatmap(stat, ax=ax, cmap=HEATMAP_CMAP, vmin=0, zorder=1)
    for x in X_EDGES:
        ax.axvline(x, color=TEXT_SECONDARY, lw=0.8, ls=(0, (3, 3)), zorder=3)
    cax = fig.add_axes([0.87, 0.1, 0.02, 0.68])
    cb = fig.colorbar(mesh, cax=cax)
    cb.set_label("share of regains in the bin", fontsize=8.5, color=TEXT_SECONDARY)
    cb.ax.tick_params(labelsize=8, colors=TEXT_SECONDARY)
    return _finish(fig, title, _wrap(fig, subtitle + " · own goal on the left, attacking left to right · dashed = thirds"),
                   "Regain location = the regain event (opponent events mirrored), else the first own event")


def plot_directness_by_type(summary: pd.DataFrame, overall: float, n_label: str) -> plt.Figure:
    """Mean path directness per regain type (95% match-bootstrap interval), with median duration/passes."""
    s = summary.sort_values("path_directness")
    fig = plt.figure(figsize=(11, 1.8 + 0.55 * len(s)), facecolor=SURFACE)
    ax = fig.add_axes([0.3, 0.16, 0.45, 0.66])
    _style_axes(ax)
    ax.grid(axis="y", visible=False)
    y = np.arange(len(s))
    ax.errorbar(s["path_directness"], y, xerr=[s["path_directness"] - s["path_directness_lo"],
                                               s["path_directness_hi"] - s["path_directness"]],
                fmt="o", ms=6, color=CLUSTER_COLORS[0], capsize=3, lw=1.5)
    ax.axvline(overall, color=TEXT_SECONDARY, lw=1, ls=(0, (4, 3)))
    ax.set_yticks(y, [TYPE_LABELS.get(t, t) for t in s["regain_type"]], fontsize=9)
    for yi, r in zip(y, s.itertuples(), strict=True):
        ax.text(1.03, yi, f"n = {r.possessions:,} · median {r.median_passes:.0f} passes, {r.median_duration_s:.0f} s",
                transform=ax.get_yaxis_transform(), va="center", fontsize=8, color=TEXT_PRIMARY)
    ax.set_xlabel("mean path directness (net progression / path length, 95% match-bootstrap interval)",
                  fontsize=8.5, color=TEXT_SECONDARY)
    return _finish(fig, "Path directness by how possession was regained (raw means)", n_label + " · dashed = all",
                   "Raw means: location and context are not held fixed here")


def plot_zone_grid(table: pd.DataFrame, value: str, counts: pd.DataFrame, title: str, subtitle: str,
                   value_label: str, min_n: int = 100, center: float | None = None) -> plt.Figure:
    """3 x 3 zone grid (thirds x channels) or any rows x columns table of a mean, with n in each cell;
    cells under ``min_n`` are greyed out."""
    fig = plt.figure(figsize=(11, 2.2 + 0.75 * len(table)), facecolor=SURFACE)
    ax = fig.add_axes([0.22, 0.16, 0.6, 0.62])
    ax.set_facecolor(NO_DATA)                      # masked (too few) cells show this grey, not the lightest colour
    v = table.to_numpy(float)
    masked = np.where(counts.to_numpy() >= min_n, v, np.nan)
    if center is None:
        im = ax.imshow(masked, cmap=HEATMAP_CMAP, aspect="auto")
    else:
        lim = np.nanmax(np.abs(masked - center))
        im = ax.imshow(masked, cmap=DIVERGING, vmin=center - lim, vmax=center + lim, aspect="auto")
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            n = int(counts.iat[i, j])
            txt = f"{v[i, j]:.2f}\nn = {n:,}" if n >= min_n else f"n = {n}\n(too few)"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8.5, color=TEXT_PRIMARY)
    ax.set_xticks(range(v.shape[1]), [str(c) for c in table.columns], fontsize=9)
    ax.set_yticks(range(v.shape[0]), [TYPE_LABELS.get(str(r), str(r)) for r in table.index], fontsize=9)
    ax.tick_params(length=0)
    cax = fig.add_axes([0.85, 0.16, 0.015, 0.62])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(value_label, fontsize=8, color=TEXT_SECONDARY)
    cb.ax.tick_params(labelsize=8, colors=TEXT_SECONDARY)
    return _finish(fig, title, _wrap(fig, subtitle + f" · cells with fewer than {min_n} possessions are grey"),
                   "Raw means of the possessions in each cell")


def plot_profile_vs_league(table: pd.DataFrame, team: str, n_team: int, n_matches: int) -> plt.Figure:
    """Team vs other teams: share of regains in each category (95% match-bootstrap interval)."""
    t = table.iloc[::-1]
    fig = plt.figure(figsize=(11, 1.9 + 0.45 * len(t)), facecolor=SURFACE)
    ax = fig.add_axes([0.3, 0.14, 0.52, 0.68])
    _style_axes(ax)
    ax.grid(axis="y", visible=False)
    y = np.arange(len(t))
    for off, pre, col, lab in ((0.14, "team", CLUSTER_COLORS[0], team), (-0.14, "league", LEAGUE_GREY, "other 19 teams")):
        ax.errorbar(t[f"{pre}_share"], y + off, xerr=[t[f"{pre}_share"] - t[f"{pre}_lo"], t[f"{pre}_hi"] - t[f"{pre}_share"]],
                    fmt="o", ms=5, color=col, capsize=2, lw=1.3, label=lab)
    ax.set_yticks(y, t.index, fontsize=8.5)
    for yi, r in zip(y, t.itertuples(), strict=True):
        ax.text(1.02, yi, f"{r.team_share:.1%} vs {r.league_share:.1%}", transform=ax.get_yaxis_transform(),
                va="center", fontsize=8, color=TEXT_PRIMARY)
    ax.set_xlabel("share of the team's open-play possessions (95% match-bootstrap interval)", fontsize=8.5,
                  color=TEXT_SECONDARY)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    return _finish(fig, f"{team} vs the rest of the league: how and where possession was regained",
                   f"Open-play possessions in the analysis sample · {team}: {n_team:,} possessions, {n_matches} matches",
                   "Descriptive shares; not adjusted for opponent or game state")


def plot_match_variation(team_match: pd.DataFrame, team: str, value_label: str, title: str) -> plt.Figure:
    """One dot per team-match; teams sorted by median."""
    med = team_match.groupby("team")["value"].median().sort_values()
    fig = plt.figure(figsize=(11, 9), facecolor=SURFACE)
    ax = fig.add_axes([0.2, 0.09, 0.76, 0.75])
    _style_axes(ax)
    ax.grid(axis="y", visible=False)
    rng = np.random.default_rng(0)
    for i, t in enumerate(med.index):
        v = team_match.loc[team_match["team"] == t, "value"].to_numpy()
        ax.scatter(v, i + rng.uniform(-0.18, 0.18, len(v)), s=12, lw=0, alpha=0.7,
                   color=CLUSTER_COLORS[0] if t == team else LEAGUE_GREY)
        ax.plot([np.quantile(v, 0.25), np.quantile(v, 0.75)], [i, i], color=TEXT_PRIMARY, lw=2.5)
        ax.scatter([np.median(v)], [i], marker="|", s=200, color=TEXT_PRIMARY, zorder=4)
    ax.set_yticks(range(len(med)), [f"{t}  ◀" if t == team else t for t in med.index], fontsize=9)
    ax.set_xlabel(f"{value_label} (one dot per team-match; bar = middle 50%, tick = median)", fontsize=8.5,
                  color=TEXT_SECONDARY)
    n = len(team_match)
    return _finish(fig, title, f"{n} team-matches, 380 matches · {team} highlighted", "Raw per-match values")


def plot_model_comparison(table: pd.DataFrame, title: str, subtitle: str) -> plt.Figure:
    """Out-of-sample R^2 gain over the Day 5 baseline (95% interval from resampling held-out matches)."""
    t = table.iloc[::-1]
    fig = plt.figure(figsize=(11, 3.4 + 0.5 * len(t)), facecolor=SURFACE)
    ax = fig.add_axes([0.32, 0.24, 0.45, 0.5])
    _style_axes(ax)
    ax.grid(axis="y", visible=False)
    y = np.arange(len(t))
    ax.errorbar(t["r2_gain_held"], y, xerr=[t["r2_gain_held"] - t["r2_gain_held_lo"], t["r2_gain_held_hi"] - t["r2_gain_held"]],
                fmt="o", ms=6, color=CLUSTER_COLORS[0], capsize=3, lw=1.5)
    ax.axvline(0, color=TEXT_SECONDARY, lw=1)
    ax.set_yticks(y, t.index, fontsize=8.5)
    for yi, r in zip(y, t.itertuples(), strict=True):
        ax.text(1.02, yi, f"R² {r.baseline_r2_held:.3f} → {r.extended_r2_held:.3f}", transform=ax.get_yaxis_transform(),
                va="center", fontsize=8, color=TEXT_PRIMARY)
    ax.set_xlabel("gain in out-of-sample R² over the Day 5 baseline (95% interval, held-out matches resampled)",
                  fontsize=8.5, color=TEXT_SECONDARY)
    return _finish(fig, title, _wrap(fig, subtitle), "Baseline = team + opponent + game state + minute + home + numbers")
