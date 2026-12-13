"""Describe clusters with football metrics (Day 3, section 6-7).

Everything here is computed *after* clustering. Shot and goal rates are interpretation
metrics, never inputs. Matches are the unit of independence for uncertainty
(bootstrap over matches, not over possessions).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PROFILE_METRICS = {
    "duration_s": "mean duration (s)",
    "n_passes": "mean pass attempts",
    "forward_distance": "mean forward ball-path distance (yd)",
    "net_progression_x": "mean net progression in x (yd)",
    "start_x": "mean start x",
    "start_y": "mean start y",
    "end_x": "mean end x",
    "end_y": "mean end y",
    "n_players": "mean players involved",
    "mean_pass_length": "mean pass length (yd)",
    "forward_pass_ratio": "mean forward-pass ratio",
    "central_share": "mean central-channel share",
    "carry_share": "mean carry share",
    "tempo": "mean tempo (forward yd/s)",
}
RATE_METRICS = {
    "final_third_entry_rate": "share with >= 1 entry into the final third (x >= 80) from outside it",
    "reached_final_third_rate": "share whose ball path reached x >= 80",
    "shot_rate": "share with an own shot (interpretation only)",
    "goal_rate": "share with an own goal (interpretation only)",
    "counter_rate": "share StatsBomb labels From Counter",
    "restart_rate": "share starting from a restart (corner, free kick, throw-in, goal kick, kick-off)",
}


def _check(df: pd.DataFrame, labels) -> np.ndarray:
    labels = np.asarray(labels)
    if df.empty:
        raise ValueError("empty input")
    if len(labels) != len(df):
        raise ValueError(f"{len(labels)} labels for {len(df)} possessions")
    return labels


def cluster_profile(df: pd.DataFrame, labels) -> pd.DataFrame:
    """One row per cluster: size, share, mean football metrics and outcome rates."""
    labels = _check(df, labels)
    d = df.assign(cluster=labels,
                  final_third_entry_rate=df["n_final_third_entries"] > 0,
                  reached_final_third_rate=df["reached_attacking_third"],
                  shot_rate=df["has_shot"], goal_rate=df["has_goal"],
                  counter_rate=df["is_counter"], restart_rate=df["from_restart"])
    g = d.groupby("cluster")
    out = pd.DataFrame({"n_possessions": g.size()})
    out["share"] = out["n_possessions"] / len(d)
    for c in PROFILE_METRICS:
        out[c] = g[c].mean()
    for c in RATE_METRICS:
        out[c] = g[c].mean()
    out["median_n_passes"] = g["n_passes"].median()
    out["median_duration_s"] = g["duration_s"].median()
    return out


def standardized_differences(Xt: np.ndarray, labels, feature_names: list[str]) -> pd.DataFrame:
    """Cluster mean of each *model input* in standard-deviation units (inputs are already scaled
    by the training-fitted scaler, so 0 = training mean)."""
    labels = np.asarray(labels)
    if len(labels) != len(Xt):
        raise ValueError("labels and matrix differ in length")
    return pd.DataFrame(Xt, columns=feature_names).assign(cluster=labels).groupby("cluster").mean()


def eta_squared(Xt: np.ndarray, labels, feature_names: list[str]) -> pd.Series:
    """Share of each input's variance explained by the clusters (between / total)."""
    labels = np.asarray(labels)
    out = {}
    for j, name in enumerate(feature_names):
        x = Xt[:, j]
        total = ((x - x.mean()) ** 2).sum()
        between = sum((labels == c).sum() * (x[labels == c].mean() - x.mean()) ** 2 for c in np.unique(labels))
        out[name] = between / total if total > 0 else np.nan
    return pd.Series(out).sort_values(ascending=False)


def representatives(Xt: np.ndarray, labels, centers: np.ndarray, n: int = 3) -> dict[int, np.ndarray]:
    """Row positions of the n possessions closest to each cluster centre (typical members)."""
    labels = np.asarray(labels)
    out = {}
    for c in range(len(centers)):
        idx = np.flatnonzero(labels == c)
        if idx.size == 0:
            out[c] = np.array([], dtype=int)
            continue
        dist = np.linalg.norm(Xt[idx] - centers[c], axis=1)
        out[c] = idx[np.argsort(dist, kind="stable")[:n]]
    return out


def shares_by_group(df: pd.DataFrame, labels, group: str) -> pd.DataFrame:
    """Cluster shares within each match or team (rows sum to 1)."""
    labels = _check(df, labels)
    return pd.crosstab(df[group].to_numpy(), labels, normalize="index")


def match_dispersion(df: pd.DataFrame, labels, min_possessions: int = 50) -> pd.DataFrame:
    """Per cluster: in how many matches it appears, and how much its share varies between matches."""
    labels = _check(df, labels)
    counts = pd.crosstab(df["match_id"].to_numpy(), labels)
    counts = counts[counts.sum(axis=1) >= min_possessions]
    shares = counts.div(counts.sum(axis=1), axis=0)
    return pd.DataFrame({"matches_present": (counts > 0).sum(), "matches": len(counts),
                         "share_median": shares.median(), "share_p10": shares.quantile(0.10),
                         "share_p90": shares.quantile(0.90)})


def team_concentration(df: pd.DataFrame, labels) -> pd.DataFrame:
    """Is a cluster dominated by one team? Largest team share of the cluster vs that team's
    share of all possessions (lift = ratio)."""
    labels = _check(df, labels)
    overall = df["team"].value_counts(normalize=True)
    rows = []
    for c in np.unique(labels):
        teams = df.loc[labels == c, "team"].value_counts(normalize=True)
        top = teams.index[0]
        rows.append({"cluster": c, "top_team": top, "top_team_share": teams.iloc[0],
                     "top_team_overall_share": overall[top], "lift": teams.iloc[0] / overall[top],
                     "teams_present": int(teams.size)})
    return pd.DataFrame(rows).set_index("cluster")


def team_vs_league(df: pd.DataFrame, labels, team: str, n_boot: int = 1000, seed: int = 2016) -> pd.DataFrame:
    """Team's cluster shares vs the other teams', with 95% intervals from a bootstrap over matches."""
    labels = _check(df, labels)
    if team not in set(df["team"]):
        raise ValueError(f"{team} not in data")
    k = int(labels.max()) + 1
    d = df[["match_id", "team"]].assign(cluster=labels)
    is_team = d["team"] == team

    def per_match(mask):
        return pd.crosstab(d.loc[mask, "match_id"], d.loc[mask, "cluster"]).reindex(columns=range(k), fill_value=0)

    rng = np.random.default_rng(seed)
    out = {}
    for name, mask in (("team", is_team), ("rest_of_league", ~is_team)):
        counts = per_match(mask)
        point = counts.sum() / counts.to_numpy().sum()
        arr = counts.to_numpy()
        boots = np.array([(lambda s: s / s.sum())(arr[rng.integers(0, len(arr), len(arr))].sum(axis=0))
                          for _ in range(n_boot)])
        out[name] = (point, np.quantile(boots, 0.025, axis=0), np.quantile(boots, 0.975, axis=0), len(arr))
    t, r = out["team"], out["rest_of_league"]
    return pd.DataFrame({f"{team}_share": t[0].to_numpy(), f"{team}_lo": t[1], f"{team}_hi": t[2],
                         "league_share": r[0].to_numpy(), "league_lo": r[1], "league_hi": r[2],
                         "difference": t[0].to_numpy() - r[0].to_numpy(),
                         "intervals_overlap": (t[1] <= r[2]) & (r[1] <= t[2])},
                        index=pd.Index(range(k), name="cluster")).assign(team_matches=t[3], league_matches=r[3])


def add_match_context(possessions: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Home/away, opponent and score state *before* each possession, for the possession team.

    Score state comes from the possession tables themselves: possessions are ordered by
    (match, period, start clock, possession id) and each one adds ``n_goals`` to its team and
    ``n_opponent_goals`` to the other team (pipeline >= 2.5, reconciled with the official score)."""
    need = {"match_id", "home_team", "away_team"}
    if need - set(matches.columns):
        raise KeyError(f"matches need {sorted(need)}")
    p = possessions.merge(matches[["match_id", "home_team", "away_team"]], on="match_id", how="left")
    if p["home_team"].isna().any():
        raise ValueError("possessions from matches missing in the match table")
    p = p.sort_values(["match_id", "period", "start_clock_s", "possession"], kind="stable")
    home = p["team"] == p["home_team"]
    p["is_home"] = home
    p["opponent"] = np.where(home, p["away_team"], p["home_team"])
    home_goals = np.where(home, p["n_goals"], p["n_opponent_goals"])
    away_goals = np.where(home, p["n_opponent_goals"], p["n_goals"])
    g = p.assign(_h=home_goals, _a=away_goals).groupby("match_id")
    before_h = g["_h"].cumsum() - home_goals
    before_a = g["_a"].cumsum() - away_goals
    diff = np.where(home, before_h - before_a, before_a - before_h)
    p["score_diff_before"] = diff.astype(int)
    p["game_state"] = np.select([diff > 0, diff < 0], ["leading", "trailing"], "level")
    return p.drop(columns=["home_team", "away_team"]).sort_index()


def cramers_v(a, b) -> float:
    """Association between two categorical variables (0 = none, 1 = one determines the other)."""
    t = pd.crosstab(np.asarray(a), np.asarray(b)).to_numpy().astype(float)
    n = t.sum()
    if n == 0 or min(t.shape) < 2:
        return 0.0
    expected = t.sum(axis=1, keepdims=True) * t.sum(axis=0, keepdims=True) / n
    chi2 = ((t - expected) ** 2 / expected).sum()
    return float(np.sqrt(chi2 / (n * (min(t.shape) - 1))))


def shares_within(df: pd.DataFrame, labels, team: str, by: str) -> pd.DataFrame:
    """Cluster shares of ``team`` and of all other teams within each level of ``by`` (e.g. game state)."""
    labels = _check(df, labels)
    d = df.assign(cluster=labels, side=np.where(df["team"] == team, team, "others"))
    t = d.groupby([by, "side", "cluster"]).size().unstack("cluster", fill_value=0)
    n = t.sum(axis=1)
    return t.div(n, axis=0).assign(possessions=n)


def bimodality_coefficient(x) -> float:
    """Sarle's bimodality coefficient (sample-size corrected); > 5/9 (0.555) suggests bimodality."""
    from scipy.stats import kurtosis, skew
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 4:
        raise ValueError("need at least 4 values")
    g, k = skew(x), kurtosis(x)
    return float((g ** 2 + 1) / (k + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))))


def two_cluster_projection(Xt: np.ndarray, centers: np.ndarray, seed: int = 0) -> dict:
    """For k = 2: project possessions on the line joining the two centres. Two separate groups give a
    bimodal projection; a cut through one continuous cloud gives a unimodal one. Compared with the same
    projection of column-permuted data (null)."""
    if centers.shape[0] != 2:
        raise ValueError("defined for two clusters")
    d = (centers[1] - centers[0]) / np.linalg.norm(centers[1] - centers[0])
    rng = np.random.default_rng(seed)
    null = np.column_stack([rng.permutation(Xt[:, j]) for j in range(Xt.shape[1])])
    z = Xt @ d
    return {"bimodality_coefficient": bimodality_coefficient(z),
            "bimodality_coefficient_null": bimodality_coefficient(null @ d),
            "histogram_counts": np.histogram(z, bins=30)[0].tolist()}
