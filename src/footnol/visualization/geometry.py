"""Figures for the Day 7 geometry analysis. Every figure reads the saved outputs of
scripts/run_geometry_analysis.py, states its sample and says which matches (training, validation, season)
it uses. Colour never carries identity alone (legends and labels name every series)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from footnol.analytics.possessions import X_EDGES
from footnol.paths import VISUALIZATION_DIR
from footnol.visualization.clusters import CLUSTER_COLORS, _wrap
from footnol.visualization.pitch import (
    HEATMAP_CMAP,
    PITCH_LINES,
    SURFACE,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    _pitch,
    save_figure,
)
from footnol.visualization.possessions import LEAGUE_GREY, _finish, _style_axes
from footnol.visualization.regains import NO_DATA, TYPE_LABELS

BLUE, ORANGE, GREEN, YELLOW = CLUSTER_COLORS[0], CLUSTER_COLORS[1], CLUSTER_COLORS[2], CLUSTER_COLORS[3]
TYPES = ("goalkeeper", "interception", "tackle_duel", "opponent_error", "same_team")
OUTCOME_LABELS = {"path_directness": "path directness", "straightness": "straightness",
                  "forward_share": "forward share", "backward_share": "backward share",
                  "path_net_progression": "net progression (yd)", "vertical_speed": "vertical speed (yd/s)",
                  "available_space_use": "available-space use"}
MODEL_LABELS = {"A": "A  Day 5 context baseline", "A+T3": "A + type + third (Day 6)", "B": "B  geometry only",
                "C": "C  geometry + context", "D": "D  geometry + regain type", "A+G": "A + geometry",
                "E": "E  geometry + team + type + context", "E+third": "E + regain third"}


def _xthirds(ax):
    for x in X_EDGES:
        ax.axvline(x, color=PITCH_LINES, lw=0.8, ls=(0, (3, 3)), zorder=0)


def plot_start_vs_directness(df: pd.DataFrame, profile: pd.DataFrame, curve: pd.DataFrame, n_train: int) -> plt.Figure:
    fig = plt.figure(figsize=(11, 6.4), facecolor=SURFACE)
    ax = fig.add_axes([0.08, 0.14, 0.74, 0.66])
    _style_axes(ax)
    hb = ax.hexbin(df["start_x"], df["path_directness"], gridsize=(60, 30), extent=(0, 120, -1, 1), cmap="Greys",
                   mincnt=1, bins="log", linewidths=0, alpha=0.55, zorder=1)
    ok = ~profile["small"]
    p = profile[ok]
    ax.errorbar(p["bin_mid"], p["mean"], yerr=[p["mean"] - p["lo"], p["hi"] - p["mean"]], fmt="o", ms=4.5, color=BLUE,
                capsize=2, lw=1.2, zorder=4, label="5-yd bin mean, all 380 matches (95% match bootstrap)")
    ax.fill_between(curve["start_x"], curve["lo"], curve["hi"], color=ORANGE, alpha=0.25, lw=0, zorder=2)
    ax.plot(curve["start_x"], curve["fit"], color=ORANGE, lw=2, zorder=3,
            label=f"geometry model B, training matches ({n_train:,} possessions), start_y = 40")
    _xthirds(ax)
    ax.set_xlim(0, 120)
    ax.set_ylim(-1, 1)
    ax.set_xlabel("start x of the possession (yd from own goal line; attacking left to right)", fontsize=9,
                  color=TEXT_SECONDARY)
    ax.set_ylabel("path directness (net progression / path length)", fontsize=9, color=TEXT_SECONDARY)
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    cax = fig.add_axes([0.85, 0.14, 0.015, 0.66])
    cb = fig.colorbar(hb, cax=cax)
    cb.set_label("possessions per hexagon (log scale)", fontsize=8, color=TEXT_SECONDARY)
    cb.ax.tick_params(labelsize=7, colors=TEXT_SECONDARY)
    return _finish(fig, "Where a possession starts and how direct it is",
                   _wrap(fig, f"{len(df):,} open-play possessions, 380 matches (season, includes the re-used test "
                              "matches) · dashed = thirds · bins under 50 possessions omitted"),
                   "Directness is bounded above by (120 - start x) / path length")


def plot_directness_map(grid: pd.DataFrame, n: int, min_n: int = 50) -> plt.Figure:
    pitch = _pitch(line_zorder=3, line_color=PITCH_LINES)
    fig = plt.figure(figsize=(10, 7.6), facecolor=SURFACE)
    ax = fig.add_axes([0.05, 0.1, 0.8, 0.68])
    pitch.draw(ax=ax)
    g = grid[grid["size"] >= min_n]
    vmin, vmax = float(g["mean"].min()), float(g["mean"].max())
    for r in grid.itertuples():
        ok = r.size >= min_n
        val = (r.mean - vmin) / (vmax - vmin) if ok else None
        # lowest value maps to a light blue, never to white (white would read as "no data")
        ax.add_patch(plt.Rectangle((r.xb, r.yb), 10, 10, color=HEATMAP_CMAP(0.12 + 0.88 * val) if ok else NO_DATA,
                                   zorder=1, lw=0))
        txt = f"{r.mean:.2f}" if ok else f"n={r.size}"
        ax.text(r.xb + 5, r.yb + 5, txt, ha="center", va="center", fontsize=7,
                color="white" if ok and val > 0.6 else TEXT_PRIMARY, zorder=4)
    from matplotlib.colors import LinearSegmentedColormap
    shifted = LinearSegmentedColormap.from_list("shifted", HEATMAP_CMAP(np.linspace(0.12, 1, 256)))
    sm = plt.cm.ScalarMappable(cmap=shifted, norm=plt.Normalize(vmin, vmax))
    cax = fig.add_axes([0.87, 0.1, 0.02, 0.68])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label("mean path directness of possessions starting in the cell", fontsize=8.5, color=TEXT_SECONDARY)
    cb.ax.tick_params(labelsize=8, colors=TEXT_SECONDARY)
    return _finish(fig, "Path directness by start location",
                   _wrap(fig, f"{n:,} open-play possessions, 380 matches (season) · 10 x 10 yd cells, own goal on the "
                              f"left · grey = fewer than {min_n} possessions (count shown)"),
                   "Raw cell means: nothing else held fixed")


def plot_type_adjustments(raw: pd.Series, coefs: dict[str, pd.DataFrame], matched: pd.DataFrame) -> plt.Figure:
    """Difference from ball recoveries: raw, Day 6 model, geometry models, matched cells."""
    series = [("raw difference (season)", None, LEAGUE_GREY, "D"),
              ("Day 6 model A + type + third (training)", "A+T3", YELLOW, "s"),
              ("D: geometry + type (training)", "D", BLUE, "o"),
              ("E: geometry + team + type + context (training)", "E", GREEN, "o"),
              ("matched 5-yd x channel cells (season)", "matched", ORANGE, "^")]
    fig = plt.figure(figsize=(11, 6.6), facecolor=SURFACE)
    ax = fig.add_axes([0.25, 0.2, 0.7, 0.6])
    _style_axes(ax)
    ax.grid(axis="y", visible=False)
    y0 = np.arange(len(TYPES))[::-1]
    off = np.linspace(0.3, -0.3, len(series))
    for (lab, key, col, mk), o in zip(series, off, strict=True):
        for t, yy in zip(TYPES, y0, strict=True):
            if key is None:
                ax.plot(raw[t], yy + o, mk, color=col, ms=5, label=lab if t == TYPES[0] else None)
                continue
            if key == "matched":
                r = matched.set_index("level").loc[t]
                est, lo, hi = r["matched_difference"], r["lo"], r["hi"]
            else:
                r = coefs[key].loc[f"regain_type[{t}]"]
                est, lo, hi = r["estimate"], r["lo"], r["hi"]
            ax.errorbar(est, yy + o, xerr=[[est - lo], [hi - est]], fmt=mk, ms=5, color=col, capsize=2, lw=1.2,
                        label=lab if t == TYPES[0] else None)
    ax.axvline(0, color=TEXT_SECONDARY, lw=1)
    ax.set_yticks(y0, [TYPE_LABELS[t] for t in TYPES], fontsize=9)
    ax.set_xlabel("difference in path directness from ball recoveries (95% match-bootstrap interval)", fontsize=8.5,
                  color=TEXT_SECONDARY)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.12), ncol=2, fontsize=8, frameon=False)
    return _finish(fig, "How possession was regained: raw vs location-adjusted differences",
                   _wrap(fig, "Reference = ball recovery. Training: 228 matches, 17,242 possessions; season: 380 matches, "
                              "28,631 possessions"),
                   "Model estimates hold the other terms fixed; matched = average within shared start cells")


def plot_model_comparison(models: pd.DataFrame, gains: pd.DataFrame) -> plt.Figure:
    order = ["A", "A+T3", "B", "C", "D", "A+G", "E", "E+third"]
    m = models.loc[order]
    fig = plt.figure(figsize=(11, 6.8), facecolor=SURFACE)
    ax = fig.add_axes([0.3, 0.22, 0.42, 0.6])
    _style_axes(ax)
    ax.grid(axis="y", visible=False)
    y = np.arange(len(order))[::-1]
    ax.barh(y, m["r2_held"], color=BLUE, height=0.55, label="validation R² (76 matches, 5,610 possessions)")
    ax.plot(m["r2_train"], y, "o", mfc="white", mec=TEXT_PRIMARY, ms=6, label="training R² (228 matches, 17,242)")
    ax.set_yticks(y, [MODEL_LABELS[k] for k in order], fontsize=8.5)
    ax.set_xlabel("R² of path directness", fontsize=9, color=TEXT_SECONDARY)
    g = gains.set_index("model")
    for yy, k in zip(y, order, strict=True):
        txt = f"{m.loc[k, 'columns']:.0f} cols"
        if k in g.index:
            r = g.loc[k]
            txt += f" · vs {r['reference']}: {r['r2_gain_held']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]"
        ax.text(1.02, yy, txt, transform=ax.get_yaxis_transform(), va="center", fontsize=7.5, color=TEXT_PRIMARY)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8, frameon=False)
    return _finish(fig, "Nested models: start coordinates carry the location signal",
                   _wrap(fig, "OLS fitted on training matches, scored on validation matches · right: validation R² gain "
                              "over the named reference model, 95% interval from resampling validation matches"),
                   "Geometry = restricted cubic splines of start x (5 knots) and start y (4 knots), knots from training")


def plot_team_effects(tables: dict[str, pd.DataFrame], team: str) -> plt.Figure:
    t = tables["A+G"].sort_values("estimate")
    fig = plt.figure(figsize=(11, 8.2), facecolor=SURFACE)
    ax = fig.add_axes([0.25, 0.12, 0.6, 0.72])
    _style_axes(ax)
    ax.grid(axis="y", visible=False)
    y = np.arange(len(t))
    for key, col, off, lab in (("A", LEAGUE_GREY, 0.17, "Day 5 context model A"),
                               ("A+G", BLUE, -0.17, "A + start geometry")):
        r = tables[key].loc[t.index]
        ax.errorbar(r["estimate"], y + off, xerr=[r["estimate"] - r["lo"], r["hi"] - r["estimate"]], fmt="o", ms=4.5,
                    color=col, capsize=2, lw=1.1, label=lab + " (95%)")
    raw = tables["raw"].loc[t.index]
    ax.plot(raw["estimate"], y, "d", mfc="white", mec=TEXT_PRIMARY, ms=5, label="raw (team only)")
    ax.axvline(0, color=TEXT_SECONDARY, lw=1)
    labels = [f"{n}  ({int(tables['A+G'].loc[n, 'rank_lo'])}-{int(tables['A+G'].loc[n, 'rank_hi'])})" for n in t.index]
    ax.set_yticks(y, labels, fontsize=8.5)
    for lbl in ax.get_yticklabels():
        if lbl.get_text().startswith(team):
            lbl.set_fontweight("bold")
            lbl.set_color(TEXT_PRIMARY)
    ax.set_xlabel("team effect on path directness (difference from the average team)", fontsize=9, color=TEXT_SECONDARY)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    return _finish(fig, "Team differences in directness before and after start-geometry adjustment",
                   _wrap(fig, "Season: 380 matches, 28,631 possessions (includes the re-used test matches) · brackets: "
                              "95% bootstrap interval of the rank after geometry adjustment (1 = most direct) · "
                              "2,000 match resamples"),
                   "Sum-to-zero team effects; intervals are not corrected for 20 comparisons")


def plot_team_vs_league(team_profile: pd.DataFrame, others: pd.DataFrame, effects: dict[str, dict], team: str) -> plt.Figure:
    fig = plt.figure(figsize=(11, 6.2), facecolor=SURFACE)
    ax = fig.add_axes([0.08, 0.14, 0.55, 0.66])
    _style_axes(ax)
    for d, col, lab, off in ((others, LEAGUE_GREY, "other 19 teams", -0.8), (team_profile, BLUE, team, 0.8)):
        ok = d[~d["small"]]
        ax.errorbar(ok["bin_mid"] + off, ok["mean"], yerr=[ok["mean"] - ok["lo"], ok["hi"] - ok["mean"]], fmt="o-",
                    ms=4.5, lw=1.2, capsize=2, color=col, label=f"{lab} ({int(d['possessions'].sum()):,} possessions)")
    _xthirds(ax)
    ax.set_xlim(0, 120)
    ax.set_xlabel("start x (10-yd bins; bins under 50 possessions omitted)", fontsize=9, color=TEXT_SECONDARY)
    ax.set_ylabel("mean path directness (95% match bootstrap)", fontsize=9, color=TEXT_SECONDARY)
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    lines = [f"{team} effect on path directness", ""]
    names = {"raw": "raw", "A": "Day 5 context (A)", "A+G": "A + geometry", "E": "E (+ regain type)"}
    for k, lab in names.items():
        e = effects[k]
        lines.append(f"{lab}: {e['estimate']:+.3f}")
        lines.append(f"   95% [{e['lo']:+.3f}, {e['hi']:+.3f}]")
        lines.append(f"   Bonferroni [{e['lo_bonferroni']:+.3f}, {e['hi_bonferroni']:+.3f}]")
        lines.append(f"   rank {int(e['rank'])} of 20 ({int(e['rank_lo'])}-{int(e['rank_hi'])})")
    fig.text(0.67, 0.8, "\n".join(lines), va="top", ha="left", fontsize=8.2, color=TEXT_PRIMARY, family="monospace")
    return _finish(fig, f"{team} vs the league at similar start locations",
                   _wrap(fig, "Season: 380 matches (includes the re-used test matches); possession-level means per start bin"),
                   "Effects: sum-to-zero, difference from the average team; Bonferroni = 20 teams")


def plot_matched(matched: pd.DataFrame) -> plt.Figure:
    m = matched.set_index("level").loc[list(TYPES)]
    fig = plt.figure(figsize=(11, 6.0), facecolor=SURFACE)
    ax = fig.add_axes([0.25, 0.24, 0.45, 0.56])
    _style_axes(ax)
    ax.grid(axis="y", visible=False)
    y = np.arange(len(m))[::-1]
    ax.plot(m["raw_difference"], y + 0.15, "D", mfc="white", mec=TEXT_PRIMARY, ms=5, label="raw difference")
    ax.errorbar(m["matched_difference"], y - 0.15, xerr=[m["matched_difference"] - m["lo_bonferroni"],
                                                        m["hi_bonferroni"] - m["matched_difference"]],
                fmt="none", color=ORANGE, alpha=0.45, lw=3.5, label="Bonferroni interval (5 comparisons)")
    ax.errorbar(m["matched_difference"], y - 0.15, xerr=[m["matched_difference"] - m["lo"], m["hi"] - m["matched_difference"]],
                fmt="o", ms=5, color=ORANGE, capsize=2, lw=1.2, label="matched difference (95%)")
    ax.axvline(0, color=TEXT_SECONDARY, lw=1)
    ax.set_yticks(y, [TYPE_LABELS[t] for t in m.index], fontsize=9)
    for yy, r in zip(y, m.itertuples(), strict=True):
        ax.text(1.03, yy, f"{r.level_retained:,} of {r.level_possessions:,} kept · {r.cells_eligible} cells",
                transform=ax.get_yaxis_transform(), va="center", fontsize=8, color=TEXT_PRIMARY)
    ax.set_xlabel("path directness minus ball recoveries starting in the same cell", fontsize=8.5, color=TEXT_SECONDARY)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8, frameon=False)
    mc = int(m["min_cell"].iloc[0])
    return _finish(fig, "Regain types compared at shared start locations",
                   _wrap(fig, f"Season, 380 matches · cells = 5-yd start x x 3 channels with at least {mc} possessions of "
                              "both groups; possessions outside shared cells are excluded, not extrapolated"),
                   "Observational comparison: other differences between the groups are not removed")


def plot_outcome_distributions(df: pd.DataFrame, dist: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.6), facecolor=SURFACE)
    fig.subplots_adjust(left=0.06, right=0.88, top=0.78, bottom=0.1, hspace=0.7, wspace=0.3)
    d = dist.set_index("outcome")
    for ax, o in zip(axes.flat, OUTCOME_LABELS, strict=False):
        _style_axes(ax)
        v = df[o].dropna()
        lo, hi = np.quantile(v, [0.005, 0.995])
        ax.hist(v.clip(lo, hi), bins=50, color=BLUE, alpha=0.85)
        ax.set_title(f"{OUTCOME_LABELS[o]}\nmedian {v.median():.2f} · rho(start x) {d.loc[o, 'spearman_start_x']:+.2f}",
                     fontsize=8.8, color=TEXT_PRIMARY)
        ax.axvline(v.median(), color=TEXT_PRIMARY, lw=1, ls=(0, (3, 2)))
        ax.tick_params(labelsize=7.5)
    ax = axes.flat[-1]
    _style_axes(ax)
    rho = d["spearman_start_x"].reindex(list(OUTCOME_LABELS))
    ax.barh(range(len(rho))[::-1], rho, color=[ORANGE if r > 0 else BLUE for r in rho])
    ax.set_yticks(range(len(rho))[::-1], [OUTCOME_LABELS[o] for o in rho.index], fontsize=7)
    ax.yaxis.tick_right()
    ax.axvline(0, color=TEXT_SECONDARY, lw=0.8)
    ax.set_title("Spearman rho with start x\n(training)", fontsize=8.8, color=TEXT_PRIMARY)
    ax.tick_params(labelsize=7.5)
    return _finish(fig, "Directional outcomes: distributions and dependence on start location",
                   _wrap(fig, f"Training matches: {len(df):,} possessions · histograms clipped to the 0.5-99.5th "
                              "percentiles for display · dashed = median"),
                   "None of these outcomes is free of geometry; forward share - backward share = path directness")


def make_all(out: Path, team: str) -> None:
    out = Path(out)
    df = pd.read_parquet(out / "analysis_table.parquet")
    train_ids = pd.read_csv(out / "train_match_ids.csv")["match_id"]
    tr = df[df["match_id"].isin(train_ids)]
    save = lambda fig, name: save_figure(fig, VISUALIZATION_DIR / f"geometry_{name}.png")  # noqa: E731
    save(plot_start_vs_directness(df, pd.read_csv(out / "profile_start_x_season.csv"),
                                  pd.read_csv(out / "geometry_curve_train.csv"), len(tr)), "start_vs_directness")
    save(plot_directness_map(pd.read_csv(out / "directness_map_season.csv"), len(df)), "directness_map")
    coefs = {k: pd.read_csv(out / f"coefficients_train_{k}.csv", index_col=0) for k in ("A+T3", "D", "E")}
    m = pd.read_csv(out / "matched_differences_season.csv")
    prim = m[(m["cells"] == "x5_channel") & (m["min_cell"] == 20) & (m["outcome"] == "path_directness")]
    raw = pd.read_csv(out / "type_raw_differences_season.csv", index_col=0)["raw_difference"]
    save(plot_type_adjustments(raw, coefs, prim), "type_raw_vs_adjusted")
    save(plot_model_comparison(pd.read_csv(out / "models_validation.csv", index_col=0),
                               pd.read_csv(out / "model_gains_validation.csv")), "model_comparison")
    tables = {k: pd.read_csv(out / f"team_effects_season_{k}.csv", index_col=0) for k in ("raw", "A", "A+G", "E")}
    save(plot_team_effects(tables, team), "team_effects")
    save(plot_team_vs_league(pd.read_csv(out / "profile_start_x_10_team.csv"), pd.read_csv(out / "profile_start_x_10_others.csv"),
                             {k: v.loc[team].to_dict() for k, v in tables.items()}, team), f"{team.lower()}_vs_league")
    save(plot_matched(prim), "matched_types")
    save(plot_outcome_distributions(tr, pd.read_csv(out / "outcome_distributions_train.csv")), "outcome_distributions")
