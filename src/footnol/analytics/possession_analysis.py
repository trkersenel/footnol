"""Descriptive possession analysis: the first tactical questions for a team-season.

Every answer is returned as a :class:`Finding` carrying its metric definition,
sample size, actual result and limitations, so reports cannot state a number
without its context. These are **descriptive** statistics: they say what
happened, not why (no causal claims).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from footnol.analytics.possessions import X_EDGES

THIRD_ORDER = ["defensive_third", "middle_third", "attacking_third"]
SEQUENCE_FEATURES = ["n_passes", "n_completed_passes", "duration_s", "n_players", "n_carries",
                     "width_y", "start_x", "max_x", "net_progression_x", "forward_pass_ratio"]


@dataclass
class Finding:
    question: str
    definition: str
    sample: str
    result: str
    limitations: str
    values: dict = field(default_factory=dict)


def add_derived(possessions: pd.DataFrame) -> pd.DataFrame:
    """Add start third, furthest third reached and forward-pass ratio (NaN if no passes)."""
    p = possessions.copy()
    p["start_third"] = pd.Categorical(p["start_zone"].str.rsplit("_", n=1).str[0], categories=THIRD_ORDER)
    p["furthest_third"] = pd.Categorical(
        np.select([p["max_x"] >= X_EDGES[1], p["max_x"] >= X_EDGES[0]], ["attacking_third", "middle_third"],
                  "defensive_third"),
        categories=THIRD_ORDER)
    # undefined (NaN), not 0, when the possession has no passes
    p["forward_pass_ratio"] = p["n_forward_passes"] / p["n_passes"].where(p["n_passes"] > 0)
    return p


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def answer_questions(possessions: pd.DataFrame, team: str) -> list[Finding]:
    """The eight Day 2 questions for ``team``; league values are given as context, not as a verdict."""
    allp = add_derived(possessions)
    p = allp[allp["team"] == team]
    n, n_matches = len(p), p["match_id"].nunique()
    league_tm = allp.groupby(["match_id", "team"]).size()
    out: list[Finding] = []

    per_match = p.groupby("match_id").size()
    out.append(Finding(
        "1. Possessions per match",
        "StatsBomb possession chains of the team with at least one on-ball action (administrative chains excluded), per match.",
        f"{n} possessions in {n_matches} matches; league: {len(league_tm)} team-matches",
        f"mean {per_match.mean():.1f} (sd {per_match.std():.1f}, range {per_match.min()}-{per_match.max()}); "
        f"league team-match mean {league_tm.mean():.1f}",
        "A new chain also starts after restarts by the same team, so this counts chains, not changes of team.",
        {"mean": per_match.mean(), "league_mean": league_tm.mean()}))

    share = p["start_third"].value_counts(normalize=True).reindex(THIRD_ORDER)
    lshare = allp["start_third"].value_counts(normalize=True).reindex(THIRD_ORDER)
    out.append(Finding(
        "2. Where possessions begin",
        "Third of the first on-ball event of the possession team; StatsBomb x: defensive < 40 ≤ middle < 80 ≤ attacking (120 x 80 grid).",
        f"{n} possessions",
        ", ".join(f"{t.replace('_', ' ')} {_pct(share[t])} (league {_pct(lshare[t])})" for t in THIRD_ORDER),
        "Restarts (throw-ins, goal kicks) fix the start location by rule, so starts mix tactics and game events.",
        {t: share[t] for t in THIRD_ORDER}))

    d = p[p["start_third"] == "defensive_third"]
    ld = allp[allp["start_third"] == "defensive_third"]
    out.append(Finding(
        "3. Progression from the defensive to the attacking third",
        "Share of possessions starting in the defensive third whose ball path (event locations, completed-pass "
        "ends, carry ends) reaches x ≥ 80.",
        f"{len(d)} possessions starting in the defensive third; league {len(ld)}",
        f"{_pct(d['reached_attacking_third'].mean())} reach the attacking third, {_pct(d['has_shot'].mean())} end in a "
        f"shot (league: {_pct(ld['reached_attacking_third'].mean())} and {_pct(ld['has_shot'].mean())})",
        "Reaching x ≥ 80 once (e.g. a long ball) counts, whether or not the team kept the ball there.",
        {"reach": d["reached_attacking_third"].mean(), "league_reach": ld["reached_attacking_third"].mean()}))

    out.append(Finding(
        "4. Passes in a typical possession",
        "Pass events (attempts) by the possession team in the chain.",
        f"{n} possessions",
        f"median {p['n_passes'].median():.0f}, mean {p['n_passes'].mean():.2f}, 0 passes in {_pct((p['n_passes'] == 0).mean())}, "
        f"≥ 10 passes in {_pct((p['n_passes'] >= 10).mean())} (league median {allp['n_passes'].median():.0f}, mean {allp['n_passes'].mean():.2f})",
        "Heavily right-skewed: the mean is pulled up by long spells; the median describes the typical chain.",
        {"median": p["n_passes"].median(), "mean": p["n_passes"].mean()}))

    out.append(Finding(
        "5. Possession duration",
        "Time from the first to the last non-administrative event of the chain, on the monotonic period clock (seconds).",
        f"{n} possessions",
        f"median {p['duration_s'].median():.1f} s, mean {p['duration_s'].mean():.1f} s, 90th percentile "
        f"{p['duration_s'].quantile(.9):.1f} s (league median {allp['duration_s'].median():.1f} s, mean {allp['duration_s'].mean():.1f} s)",
        "Includes stoppages inside a chain (e.g. a foul without a new possession) and ends at the last event, "
        "not when the ball actually went out.",
        {"median": p["duration_s"].median(), "mean": p["duration_s"].mean()}))

    s = p[p["has_shot"]]
    in_team_matches = allp["match_id"].isin(p["match_id"].unique()) & (allp["team"] != team)
    transition_shots = int(allp.loc[in_team_matches, "n_opponent_shots"].sum())
    out.append(Finding(
        "6. Possessions ending with shots",
        "Possessions with at least one shot by the possession team (`has_shot`).",
        f"{len(s)} of {n} possessions",
        f"{_pct(len(s) / n)} of possessions (league {_pct(allp['has_shot'].mean())}). By start third: "
        + ", ".join(f"{t.replace('_', ' ')} {int((s['start_third'] == t).sum())}" for t in THIRD_ORDER)
        + ". Most common origins: " + ", ".join(f"{k} {v}" for k, v in s["play_pattern"].value_counts().head(4).items()),
        "Shots taken before StatsBomb opens a new possession (quick transitions) sit in the opponent's chain and are "
        f"not counted here: {transition_shots} such {team} shots, recorded as `n_opponent_shots` on opponents' chains.",
        {"share": len(s) / n}))

    g = p[p["has_goal"]]
    out.append(Finding(
        "7. Possessions resulting in goals",
        "Possessions with a goal by the possession team (shot outcome Goal or `Own Goal For`).",
        f"{len(g)} possessions",
        f"{len(g)} goal possessions ({_pct(len(g) / n)} of all). By start third: "
        + ", ".join(f"{t.replace('_', ' ')} {int((g['start_third'] == t).sum())}" for t in THIRD_ORDER)
        + "; origins: " + ", ".join(f"{k} {v}" for k, v in g["play_pattern"].value_counts().items())
        + f"; median {g['n_passes'].median():.0f} passes and {g['duration_s'].median():.1f} s",
        f"n = {len(g)} is small: splits by origin or zone are anecdotal, not patterns.",
        {"n": len(g)}))

    att = p[p["reached_attacking_third"]]
    cmp = compare_sequences(att)
    out.append(Finding(
        "8. Successful vs unsuccessful attacking sequences",
        "Attacking sequence = possession whose ball path reaches the attacking third; successful = it ends with a "
        "shot by the possession team. Medians compared (table below).",
        f"{len(att)} attacking sequences: {int(att['has_shot'].sum())} with a shot, {int((~att['has_shot']).sum())} without",
        "Sequences with a shot reach further (median max x "
        f"{cmp.loc['max_x', 'with_shot']:.1f} vs {cmp.loc['max_x', 'without_shot']:.1f}) and start higher (median start x "
        f"{cmp.loc['start_x', 'with_shot']:.1f} vs {cmp.loc['start_x', 'without_shot']:.1f}); passes "
        f"{cmp.loc['n_passes', 'with_shot']:.0f} vs {cmp.loc['n_passes', 'without_shot']:.0f}, duration "
        f"{cmp.loc['duration_s', 'with_shot']:.1f} vs {cmp.loc['duration_s', 'without_shot']:.1f} s, width "
        f"{cmp.loc['width_y', 'with_shot']:.1f} vs {cmp.loc['width_y', 'without_shot']:.1f}",
        "Descriptive only. 'Max x' is partly the outcome itself (shots are taken near goal), so it cannot explain "
        "success. Differences in medians are not tested for significance here.",
        {"table": cmp}))
    return out


def compare_sequences(attacking: pd.DataFrame) -> pd.DataFrame:
    """Median and IQR of sequence features for attacking sequences with vs without a shot."""
    a = add_derived(attacking) if "forward_pass_ratio" not in attacking else attacking
    rows = {}
    for label, grp in (("with_shot", a[a["has_shot"]]), ("without_shot", a[~a["has_shot"]])):
        rows[label] = grp[SEQUENCE_FEATURES].median()
        rows[f"{label}_iqr"] = grp[SEQUENCE_FEATURES].quantile(.75) - grp[SEQUENCE_FEATURES].quantile(.25)
        rows[f"{label}_n"] = grp[SEQUENCE_FEATURES].notna().sum()
    return pd.DataFrame(rows)


def progression_matrix(possessions: pd.DataFrame) -> pd.DataFrame:
    """Row-normalised share (%) of possessions by start third (rows) x furthest third reached (columns),
    plus row counts and the share ending in a shot."""
    p = add_derived(possessions)
    m = pd.crosstab(p["start_third"], p["furthest_third"], normalize="index").reindex(
        index=THIRD_ORDER, columns=THIRD_ORDER, fill_value=0) * 100
    m["n"] = p["start_third"].value_counts().reindex(THIRD_ORDER)
    m["shot_pct"] = p.groupby("start_third", observed=False)["has_shot"].mean().reindex(THIRD_ORDER) * 100
    return m
