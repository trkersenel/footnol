"""Season-level Team & Player Intelligence (v1), built from per-match tables.

Inputs are the small per-match tables written by ``footnol.pipeline.season``
(``team_match``, ``player_match``) plus match metadata; events are never
re-read here. All definitions are in docs/DATA_DICTIONARY.md (section 5) and
docs/SEASON_ANALYTICS.md.

Methodological rules implemented here
-------------------------------------
* Results (W/D/L, goals for/against) come from the **official scores** in match
  metadata, and every match's event-derived goals must equal them
  (``team_match_results`` raises otherwise).
* Season pass completion = season completed / season attempts (not a mean of
  match percentages).
* Possession is reported as the **unweighted mean of per-match estimates** for
  both event-based methods; neither is official possession.
* Per-90 values use event-derived clock minutes (stoppage time included).
  They are NaN, not 0, when minutes are 0 or unknown for any of the player's
  matches. ``meets_min_minutes`` flags players with enough minutes for stable rates.
* League comparisons use **per-match rates** for every team, so teams are compared
  on the same basis regardless of matches processed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_MIN_MINUTES = 900  # = 10 full matches; below this, per-90 rates are too noisy to rank


def _pct(num, den):
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den == 0, np.nan, 100.0 * num / den)


def team_match_results(team_match: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """One row per team per match: own stats, the opponent's stats, official result.

    Raises ``ValueError`` if any event-derived goal total differs from the official score.
    """
    meta = matches[["match_id", "match_date", "home_team", "away_team", "home_score", "away_score"]]
    df = team_match.merge(meta, on="match_id", how="left", validate="many_to_one")
    if df["home_team"].isna().any():
        raise ValueError(f"matches without metadata: {sorted(df.loc[df['home_team'].isna(), 'match_id'])}")
    is_home = df["team"] == df["home_team"]
    df["venue"] = np.where(is_home, "home", "away")
    df["opponent"] = np.where(is_home, df["away_team"], df["home_team"])
    df["goals_for"] = np.where(is_home, df["home_score"], df["away_score"]).astype(int)
    df["goals_against"] = np.where(is_home, df["away_score"], df["home_score"]).astype(int)
    bad = df[df["goals"] != df["goals_for"]]
    if len(bad):
        raise ValueError(f"event goals differ from official score: {bad[['match_id', 'team', 'goals', 'goals_for']].to_dict('records')}")
    opp = team_match[["match_id", "team", "shots", "shots_on_target", "xg", "npxg", "passes"]].rename(
        columns=lambda c: c if c in ("match_id",) else f"opp_{c}")
    df = df.merge(opp, left_on=["match_id", "opponent"], right_on=["match_id", "opp_team"], how="left")
    df["result"] = np.select([df["goals_for"] > df["goals_against"], df["goals_for"] == df["goals_against"]],
                             ["W", "D"], "L")
    df["points"] = df["result"].map({"W": 3, "D": 1, "L": 0})
    return df.drop(columns=["opp_team"]).sort_values(["match_date", "match_id", "team"]).reset_index(drop=True)


def league_table(results: pd.DataFrame) -> pd.DataFrame:
    """Season summary for every team in ``results`` (totals + per-match rates)."""
    g = results.groupby("team")
    t = pd.DataFrame({
        "matches": g.size(),
        "wins": g["result"].apply(lambda s: (s == "W").sum()),
        "draws": g["result"].apply(lambda s: (s == "D").sum()),
        "losses": g["result"].apply(lambda s: (s == "L").sum()),
        "points": g["points"].sum(),
        "goals_for": g["goals_for"].sum(),
        "goals_against": g["goals_against"].sum(),
        "shots": g["shots"].sum(),
        "shots_on_target": g["shots_on_target"].sum(),
        "shots_against": g["opp_shots"].sum(),
        "xg": g["xg"].sum(),
        "npxg": g["npxg"].sum(),
        "xg_against": g["opp_xg"].sum(),
        "passes": g["passes"].sum(),
        "passes_completed": g["passes_completed"].sum(),
        "avg_possession_pass_share": g["possession_pass_share"].mean(),
        "avg_possession_time_share": g["possession_time_share"].mean(),
    })
    t["goal_difference"] = t["goals_for"] - t["goals_against"]
    t["pass_completion_pct"] = _pct(t["passes_completed"], t["passes"])
    for col in ("points", "goals_for", "goals_against", "shots", "shots_on_target", "shots_against",
                "xg", "npxg", "xg_against", "passes"):
        t[f"{col}_per_match"] = t[col] / t["matches"]
    t["xg_difference_per_match"] = t["xg_per_match"] - t["xg_against_per_match"]
    t = t.sort_values(["points", "goal_difference", "goals_for"], ascending=False)
    t.insert(0, "position", range(1, len(t) + 1))
    return t


# Metrics where a *lower* value is better (rank 1 = lowest).
LOWER_IS_BETTER = frozenset({"goals_against_per_match", "xg_against_per_match", "shots_against_per_match", "losses"})


# Style descriptors: neither direction is "better"; the percentile then means "higher than X% of teams".
STYLE_METRICS = frozenset({"possessions_per_match", "avg_passes", "avg_duration_s", "share_counter",
                           "avg_possession_pass_share", "avg_possession_time_share", "passes_per_match"})


def league_percentiles(table: pd.DataFrame, team: str, metrics: list[str]) -> pd.DataFrame:
    """Where ``team`` ranks among all teams in ``table`` for each metric.

    ``rank`` 1 = best (direction from ``LOWER_IS_BETTER``); ``percentile`` = share of the
    *other* teams the team is strictly better than (0-100). Comparison group = every
    team in ``table`` (e.g. all 20 teams of the season), each over all its processed matches.
    """
    rows = []
    for m in metrics:
        values = table[m]
        better_low = m in LOWER_IS_BETTER
        v = values[team]
        others = values.drop(team)
        beats = (others > v).sum() if better_low else (others < v).sum()
        rank = int((values < v).sum() + 1) if better_low else int((values > v).sum() + 1)
        rows.append({"metric": m, "value": v, "league_median": float(values.median()),
                     "rank": rank, "of": len(values), "percentile": round(100.0 * beats / len(others), 1),
                     "direction": "style: higher = more" if m in STYLE_METRICS
                     else ("lower is better" if better_low else "higher is better")})
    return pd.DataFrame(rows)


def player_season_summary(player_match: pd.DataFrame, team: str,
                          min_minutes: float = DEFAULT_MIN_MINUTES) -> pd.DataFrame:
    """Season totals and per-90 rates for one team's players."""
    pm = player_match[player_match["team"] == team]
    g = pm.groupby("player_id")
    out = pd.DataFrame({
        "player": g["player"].agg(lambda s: s.dropna().iloc[0] if s.notna().any() else None),
        "main_position": g["main_position"].agg(lambda s: s.dropna().value_counts().index[0] if s.notna().any() else None),
        "appearances": g["minutes"].apply(lambda s: int((s > 0).sum())),
        "matches_minutes_unknown": g["minutes"].apply(lambda s: int(s.isna().sum())),
        "minutes": g["minutes"].sum(min_count=1),
    })
    for col in ("goals", "assists", "shots", "shots_on_target", "xg", "passes", "passes_completed",
                "key_passes", "chances_created"):
        out[col] = g[col].sum()
    out["pass_completion_pct"] = _pct(out["passes_completed"], out["passes"])
    usable = (out["minutes"] > 0) & (out["matches_minutes_unknown"] == 0)
    for col in ("goals", "xg", "shots", "passes", "assists", "key_passes"):
        out[f"{col}_per90"] = np.where(usable, out[col] / out["minutes"] * 90.0, np.nan)
    out["meets_min_minutes"] = out["minutes"].fillna(0) >= min_minutes
    out["goals_minus_xg"] = out["goals"] - out["xg"]
    return out.reset_index().sort_values("minutes", ascending=False).reset_index(drop=True)


def possession_profile(poss: pd.DataFrame) -> pd.DataFrame:
    """Per-team possession style indicators (per match and per possession)."""
    g = poss.groupby("team")
    return pd.DataFrame({
        "possessions": g.size(),
        "possessions_per_match": g.size() / g["match_id"].nunique(),
        "share_reaching_attacking_third": 100 * g["reached_attacking_third"].mean(),
        "share_ending_in_shot": 100 * g["has_shot"].mean(),
        "xg_per_possession": g["xg"].mean(),
        "avg_passes": g["n_passes"].mean(),
        "avg_duration_s": g["duration_s"].mean(),
        "share_counter": 100 * g["is_counter"].mean(),
    })
