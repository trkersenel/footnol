"""Figures for the Day 3 clustering experiments.

Clusters are shown as "C1..Ck" with direct text labels on every mark (the categorical
palette fails 3:1 contrast against white for slots 2-5, so colour never carries identity
alone). One measure per axis; no dual axes. Sample sizes in every subtitle.
"""

from __future__ import annotations

import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from footnol.analytics.possessions import X_EDGES
from footnol.visualization.pitch import (
    HEATMAP_CMAP,
    PITCH_LINES,
    SURFACE,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    _pitch,
)
from footnol.visualization.possessions import LEAGUE_GREY, _finish, _style_axes

# Validated categorical order (dataviz reference palette, light mode), assigned in fixed order.
CLUSTER_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
DIVERGING = LinearSegmentedColormap.from_list("blue_grey_orange", ["#1757ac", "#84b9f3", "#e8e8e8", "#f9a774", "#c2521b"])


def _wrap(fig: plt.Figure, text: str) -> str:
    """Wrap a subtitle to the figure width (about 15 characters per inch at subtitle size)."""
    return textwrap.fill(text, width=int(fig.get_figwidth() * 15))


def cluster_name(c: int) -> str:
    return f"C{c + 1}"


def plot_k_selection(evaluation: pd.DataFrame, chosen_k: int, null: pd.DataFrame, n_train: int, n_test: int,
                     feature_set: str) -> plt.Figure:
    """Six small multiples, one metric each, against k; the chosen k marked."""
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6), facecolor=SURFACE)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.82, bottom=0.11, wspace=0.28, hspace=0.5)
    k = evaluation["k"]
    panels = [
        ("Silhouette (higher = better separated)", [("silhouette_test", "held-out matches"),
                                                    ("silhouette_train", "training matches")]),
        ("Davies-Bouldin (lower = better)", [("davies_bouldin_test", "held-out")]),
        ("Calinski-Harabasz (higher = better)", [("calinski_harabasz_test", "held-out")]),
        ("Seed stability: ARI between 10 seeds", [("seed_ari_min", "minimum"), ("seed_ari_mean", "mean")]),
        ("Replication on held-out matches (ARI)", [("replication_ari", "train model vs model fitted on held-out")]),
        ("Smallest cluster (share of possessions)", [("min_cluster_share", "training")]),
    ]
    for ax, (title, series) in zip(axes.ravel(), panels, strict=True):
        _style_axes(ax)
        for i, (col, label) in enumerate(series):
            ax.plot(k, evaluation[col], marker="o", ms=5, lw=2, color=CLUSTER_COLORS[0] if i == 0 else LEAGUE_GREY,
                    label=label)
        if title.startswith("Silhouette") and not null.empty:
            ax.scatter(null["k"], null["silhouette_null_mean"], marker="x", s=40, color=TEXT_PRIMARY, zorder=4,
                       label="null: columns permuted")
        if "ARI" in title:
            ax.axhline(0.6, color=TEXT_SECONDARY, lw=1, ls=(0, (4, 3)))
            ax.text(k.min(), 0.59, "pre-registered 0.6", ha="left", va="top", fontsize=7.5, color=TEXT_SECONDARY)
        ax.axvline(chosen_k, color=PITCH_LINES, lw=6, alpha=0.5, zorder=0)
        ax.set_title(title, fontsize=9.5, color=TEXT_PRIMARY, loc="left")
        ax.set_xticks(k)
        ax.set_xlabel("k (number of clusters)", fontsize=8.5, color=TEXT_SECONDARY)
        if len(series) > 1 or title.startswith("Silhouette"):
            ax.legend(fontsize=7.5, frameon=False, loc="best")
    return _finish(fig, f"Choosing k: K-Means on feature set {feature_set}",
                   f"Fitted on {n_train:,} possessions from training matches; indices on {n_test:,} possessions from "
                   f"held-out matches · shaded column = chosen k = {chosen_k}",
                   "No single metric decides k; ARI threshold 0.6 was fixed before the experiment")


def plot_correlation(rho: pd.DataFrame, selected: list[str], n: int) -> plt.Figure:
    fig = plt.figure(figsize=(11, 10.4), facecolor=SURFACE)
    ax = fig.add_axes([0.2, 0.2, 0.66, 0.66])
    im = ax.imshow(rho.to_numpy(), cmap=DIVERGING, vmin=-1, vmax=1)
    names = [f"{c} *" if c in selected else c for c in rho.columns]
    ax.set_xticks(range(len(names)), names, rotation=60, ha="right", fontsize=8, color=TEXT_PRIMARY)
    ax.set_yticks(range(len(names)), names, fontsize=8, color=TEXT_PRIMARY)
    for i in range(len(rho)):
        for j in range(len(rho)):
            v = rho.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.6,
                    color=SURFACE if abs(v) > 0.6 else TEXT_PRIMARY)
    cax = fig.add_axes([0.88, 0.2, 0.015, 0.66])
    fig.colorbar(im, cax=cax).ax.tick_params(labelsize=8, colors=TEXT_SECONDARY)
    return _finish(fig, "Candidate features: Spearman correlation (training matches)",
                   f"{n:,} scoped possessions from training matches · * = selected for clustering (set A)",
                   "|rho| >= 0.7 treated as redundant: one variable per block kept")


def plot_profile_heatmap(diffs: pd.DataFrame, shares: pd.Series, n_test: int, split_label: str = "Held-out") -> plt.Figure:
    k, f = diffs.shape
    fig = plt.figure(figsize=(11, 2.2 + 0.62 * k), facecolor=SURFACE)
    ax = fig.add_axes([0.16, 0.2, 0.7, 0.6])
    lim = max(1.5, float(np.abs(diffs.to_numpy()).max()))
    im = ax.imshow(diffs.to_numpy(), cmap=DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(f), [c.replace("_", "\n", 1) if len(c) > 12 else c for c in diffs.columns],
                  fontsize=8.5, color=TEXT_PRIMARY)
    ax.set_yticks(range(k), [f"{cluster_name(c)}  ({shares.iloc[c]:.0%})" for c in range(k)], fontsize=9.5)
    for i in range(k):
        for j in range(f):
            v = diffs.iat[i, j]
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=8.5,
                    color=SURFACE if abs(v) > 0.55 * lim else TEXT_PRIMARY)
    ax.tick_params(length=0)
    cax = fig.add_axes([0.88, 0.2, 0.015, 0.6])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("cluster mean, SD units", fontsize=8, color=TEXT_SECONDARY)
    cb.ax.tick_params(labelsize=8, colors=TEXT_SECONDARY)
    return _finish(fig, "What separates the clusters: model inputs, in standard deviations",
                   _wrap(fig, f"{split_label} matches, {n_test:,} possessions · 0 = training mean after log1p + "
                         "scaling · orange = above, blue = below"),
                   "Inputs only; outcomes (shots, goals) are not in this chart", logo=False)


def plot_football_metrics(profile: pd.DataFrame, league: dict, n_test: int, split_label: str = "held-out") -> plt.Figure:
    """Small multiples: one football metric per panel, one labelled bar per cluster."""
    metrics = [("share", "Share of possessions", "{:.0%}"), ("median_n_passes", "Median pass attempts", "{:.0f}"),
               ("start_x", "Mean start x (0 = own goal)", "{:.0f}"), ("end_x", "Mean end x", "{:.0f}"),
               ("final_third_entry_rate", "Entered final third", "{:.0%}"),
               ("shot_rate", "Possession with a shot", "{:.1%}")]
    k = len(profile)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4), facecolor=SURFACE)
    fig.subplots_adjust(left=0.05, right=0.98, top=0.82, bottom=0.1, wspace=0.25, hspace=0.45)
    names = [cluster_name(c) for c in range(k)]
    for ax, (col, title, fmt) in zip(axes.ravel(), metrics, strict=True):
        _style_axes(ax)
        vals = profile[col].to_numpy()
        ax.bar(names, vals, color=CLUSTER_COLORS[:k], edgecolor=SURFACE, linewidth=2, width=0.7)
        for i, v in enumerate(vals):
            ax.text(i, v, fmt.format(v), ha="center", va="bottom", fontsize=8.5, color=TEXT_PRIMARY)
        if col in league:
            ax.axhline(league[col], color=TEXT_SECONDARY, lw=1, ls=(0, (4, 3)))
            ax.text(k - 0.5, league[col], "all", ha="right", va="bottom", fontsize=7.5, color=TEXT_SECONDARY)
        ax.set_title(title, fontsize=9.5, loc="left", color=TEXT_PRIMARY)
        ax.set_ylim(0, max(vals.max() * 1.18, 1e-9))
    return _finish(fig, f"Clusters in football terms ({split_label} matches)",
                   f"{n_test:,} possessions from {split_label} matches, labelled by the model fitted on training matches",
                   "Shot rate and end x are interpretation only, never model inputs · dashed = all clusters")


def plot_location_density(df: pd.DataFrame, labels, n_label: str) -> plt.Figure:
    """Rows: start / end location; columns: clusters. Share of the cluster's possessions per bin."""
    labels = np.asarray(labels)
    k = int(labels.max()) + 1
    pitch = _pitch(line_zorder=2, line_color=PITCH_LINES)
    fig, axes = plt.subplots(2, k, figsize=(3.3 * k, 6.2), facecolor=SURFACE)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.8, bottom=0.08, wspace=0.08, hspace=0.25)
    for r, (xcol, ycol, row) in enumerate((("start_x", "start_y", "start"), ("end_x", "end_y", "end"))):
        for c in range(k):
            ax = axes[r, c]
            pitch.draw(ax=ax)
            sub = df[labels == c]
            stat = pitch.bin_statistic(sub[xcol], sub[ycol], statistic="count", bins=(12, 8), normalize=True)
            pitch.heatmap(stat, ax=ax, cmap=HEATMAP_CMAP, vmin=0, vmax=0.12, zorder=1)
            ax.axvline(X_EDGES[1], color=TEXT_SECONDARY, lw=0.8, ls=(0, (3, 3)), zorder=3)
            if r == 0:
                ax.set_title(f"{cluster_name(c)}  (n={len(sub):,})", fontsize=10, color=TEXT_PRIMARY)
            if c == 0:
                ax.text(-0.04, 0.5, row, transform=ax.transAxes, rotation=90, ha="right", va="center",
                        fontsize=10, color=TEXT_PRIMARY)
    return _finish(fig, "Where possessions start and end, by cluster",
                   _wrap(fig, f"{n_label} · darker = larger share of that cluster (12 x 8 bins, capped at 12%) · "
                         "attacking left to right · dashed = final third"), "End location is interpretation only")


def plot_representative_paths(paths: dict[int, list[pd.DataFrame]], captions: dict[int, list[str]],
                              split_label: str = "Held-out") -> plt.Figure:
    """One pitch per cluster with the possessions closest to its centre (ordered ball path)."""
    k = len(paths)
    pitch = _pitch(line_zorder=1, line_color=PITCH_LINES)
    ncol = min(k, 3)
    nrow = int(np.ceil(k / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.8 * ncol, 4.6 * nrow + 1.2), facecolor=SURFACE)
    fig.subplots_adjust(left=0.03, right=0.97, top=0.86, bottom=0.13, wspace=0.1, hspace=0.62)
    axes = np.atleast_1d(axes).ravel()
    for c in range(len(axes)):
        ax = axes[c]
        if c >= k:
            ax.axis("off")
            continue
        pitch.draw(ax=ax)
        for i, path in enumerate(paths[c]):
            col = CLUSTER_COLORS[c] if i == 0 else (TEXT_SECONDARY if i == 1 else LEAGUE_GREY)
            ls = "-" if i == 0 else ((0, (4, 2)) if i == 1 else (0, (1, 2)))
            ax.plot(path["x"], path["y"], color=col, lw=2 if i == 0 else 1.5, ls=ls, zorder=3)
            ax.scatter(path["x"].iloc[0], path["y"].iloc[0], s=28, color=col, edgecolor=SURFACE, lw=1.5, zorder=4)
            ax.scatter(path["x"].iloc[-1], path["y"].iloc[-1], s=40, marker=">", color=col, zorder=4)
        ax.set_title(cluster_name(c), fontsize=11, color=TEXT_PRIMARY, loc="left")
        lines = [f"{('solid', 'dashed', 'dotted')[i]}: {t}" for i, t in enumerate(captions[c])]
        ax.text(0.0, -0.03, "\n".join(lines), transform=ax.transAxes, ha="left", va="top",
                fontsize=6.6, color=TEXT_SECONDARY, linespacing=1.35)
    return _finish(fig, "Representative possessions: the three closest to each cluster centre",
                   _wrap(fig, f"{split_label} matches · ordered ball path (own on-ball events, completed-pass and "
                         "carry ends) · dot = start, triangle = end · solid = closest, dashed = 2nd, dotted = 3rd"),
                   "Closest to the centre = typical inputs, not the 'best' example")


def plot_team_vs_league(tvl: pd.DataFrame, team: str, population: str = "All scoped possessions") -> plt.Figure:
    k = len(tvl)
    fig = plt.figure(figsize=(11, 2.6 + 0.7 * k), facecolor=SURFACE)
    ax = fig.add_axes([0.12, 0.16, 0.82, 0.6])
    _style_axes(ax)
    ax.grid(axis="x", color="#ececec", lw=0.8)
    ax.grid(axis="y", visible=False)
    y = np.arange(k)[::-1]
    t = tvl[f"{team}_share"].to_numpy()
    ax.errorbar(tvl["league_share"], y - 0.13, xerr=[tvl["league_share"] - tvl["league_lo"], tvl["league_hi"] - tvl["league_share"]],
                fmt="o", ms=7, color=LEAGUE_GREY, capsize=3, lw=1.5, label="other 19 teams")
    ax.errorbar(t, y + 0.13, xerr=[t - tvl[f"{team}_lo"], tvl[f"{team}_hi"] - t], fmt="o", ms=7,
                color=CLUSTER_COLORS[0], capsize=3, lw=1.5, label=team)
    for yi, v, lg in zip(y, t, tvl["league_share"], strict=True):
        ax.text(max(v, lg) + 0.02, yi, f"{team} {v:.1%} · others {lg:.1%}", va="center", fontsize=8, color=TEXT_PRIMARY)
    ax.set_yticks(y, [cluster_name(c) for c in range(k)], fontsize=10)
    ax.set_xlabel("share of the team's possessions (95% interval, bootstrap over matches)", fontsize=8.5,
                  color=TEXT_SECONDARY)
    ax.set_xlim(0, float(max(tvl[f"{team}_hi"].max(), tvl["league_hi"].max())) + 0.25)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    m_t, m_l = int(tvl["team_matches"].iloc[0]), int(tvl["league_matches"].iloc[0])
    return _finish(fig, f"{team} vs the rest of the league: cluster shares",
                   f"{population} · {team}: {m_t} matches · others: {m_l} matches (2015/16)",
                   "Descriptive; a different share is not evidence of tactical intent")


def plot_candidate_scan(results: pd.DataFrame, chosen: dict, n_train: int, n_val: int) -> plt.Figure:
    """Day 4 model selection on validation matches: one line per experiment, pre-registered gates drawn."""
    panels = [("silhouette_gap", "Silhouette minus null silhouette (validation)", None),
              ("seed_ari_min", "Seed stability: minimum ARI of 10 seeds", 0.6),
              ("bootstrap_ari_min", "Match bootstrap: minimum ARI of 20 resamples", 0.6),
              ("min_cluster_share", "Smallest cluster (share of validation possessions)", 0.05)]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), facecolor=SURFACE)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.8, bottom=0.1, wspace=0.22, hspace=0.42)
    exps = list(dict.fromkeys(results["experiment"]))
    styles = ["-", (0, (5, 2)), (0, (1, 1.5))]
    for ax, (col, title, gate) in zip(axes.ravel(), panels, strict=True):
        _style_axes(ax)
        for i, e in enumerate(exps):
            r = results[results["experiment"] == e].sort_values("k")
            ax.plot(r["k"], r[col], marker="o", ms=5, lw=2, ls=styles[i % 3], color=CLUSTER_COLORS[i], label=e)
            ax.text(r["k"].iloc[-1] + 0.1, r[col].iloc[-1], e.split("_")[0], fontsize=8, va="center",
                    color=TEXT_PRIMARY)
        if gate is not None:
            ax.axhline(gate, color=TEXT_SECONDARY, lw=1, ls=(0, (4, 3)))
            ax.text(results["k"].min(), gate, f" gate {gate}", va="bottom", fontsize=7.5, color=TEXT_SECONDARY)
        ax.scatter([chosen["k"]], [chosen[col]], s=160, facecolor="none", edgecolor=TEXT_PRIMARY, lw=1.5, zorder=5)
        ax.set_title(title, fontsize=9.5, loc="left", color=TEXT_PRIMARY)
        ax.set_xticks(sorted(results["k"].unique()))
        ax.set_xlabel("k", fontsize=8.5, color=TEXT_SECONDARY)
    axes[0, 0].legend(fontsize=7.5, frameon=False, loc="upper right")
    gate_note = "passed all gates" if chosen["passed_gates"] else "NO candidate passed the gates"
    return _finish(fig, "Day 4 model selection on validation matches (open play)",
                   f"Fitted on {n_train:,} possessions from training matches · scored on {n_val:,} from validation "
                   f"matches · circled = selected ({chosen['experiment']}, k = {chosen['k']}, {gate_note})",
                   "Test matches were not loaded for this figure · gates fixed before the experiment")
