"""Team differences in a possession-level outcome after match context (Day 5).

Unit of observation: one open-play possession. Unit of independence: one **match** (possessions of a
match share players, opponent, weather, score...). Model, fitted by ordinary least squares:

    y = intercept + team effect (sum-to-zero over the 20 teams) + opponent effect (sum-to-zero)
        + game state + minute window + home + numbers on the pitch + error

* Team and opponent effects are *fixed* effects with deviation coding: a team's effect is its
  difference from the average team, holding the other terms fixed. They are identifiable because the
  season is a double round robin (every team meets every other team home and away), so team and
  opponent are not confounded; :func:`design_rank_ok` checks this on the data actually used.
* Random team effects (mixed model) are not used: with 20 teams and 21-38 matches each, every team
  effect is estimated from hundreds of possessions, shrinkage would change little, and it would need a
  new dependency (statsmodels). Within-match dependence is handled by the **match bootstrap**
  (resampling whole matches), which gives the confidence intervals.
* Effect sizes: effects in outcome units, in possession-level SD units, and the share of match-to-match
  variance of team-match means that is between teams (ICC(1)).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# --- analysis plan (fixed before team-level results were computed) -----------------------------------
CONTEXT_TERMS = ("game_state", "minute_window", "is_home", "numbers")
REFERENCE_LEVELS = {"game_state": "level", "minute_window": "P1 0-15", "is_home": False, "numbers": "even"}
N_BOOT = 1000
BOOT_SEED = 2016
SENSITIVITY = (
    "secondary_vertical_speed", "secondary_forward_pass_ratio",         # other outcome definitions
    "composite_equal", "composite_path_heavy", "composite_speed_heavy", "composite_pass_choice_heavy",
    "start_third_adjusted",                                              # starting-location adjustment
    "min_3_passes",                                                      # excluding short possessions
    "minute_windows_30", "period_only",                                  # time-window definitions
    "no_opponent_term",                                                  # opponent adjustment off
)


def _effect_code(values: pd.Series, levels: list) -> np.ndarray:
    """Sum-to-zero coding: one column per level except the last; the last level is -1 everywhere."""
    v = values.to_numpy()
    if not set(pd.unique(v)) <= set(levels):
        raise ValueError(f"unknown levels {sorted(set(pd.unique(v)) - set(levels))[:3]}")
    X = np.zeros((len(v), len(levels) - 1))
    for j, lev in enumerate(levels[:-1]):
        X[:, j] = v == lev
    X[v == levels[-1], :] = -1.0
    return X


def _treatment(values: pd.Series, reference) -> tuple[np.ndarray, list]:
    levels = [x for x in sorted(pd.unique(values), key=str) if x != reference]
    v = values.to_numpy()
    return np.column_stack([v == lev for lev in levels]).astype(float) if levels else np.empty((len(v), 0)), levels


def design(df: pd.DataFrame, teams: list[str], context=CONTEXT_TERMS, opponent: bool = True,
           extra: dict | None = None) -> tuple[np.ndarray, list[str]]:
    """Design matrix and column names. ``extra`` adds categorical terms {column: reference level}."""
    cols, names = [np.ones(len(df))], ["intercept"]
    cols.append(_effect_code(df["team"], teams))
    names += [f"team[{t}]" for t in teams[:-1]]
    if opponent:
        cols.append(_effect_code(df["opponent"], teams))
        names += [f"opponent[{t}]" for t in teams[:-1]]
    terms = {c: REFERENCE_LEVELS[c] for c in context}
    terms.update(extra or {})
    for c, ref in terms.items():
        X, levels = _treatment(df[c], ref)
        cols.append(X)
        names += [f"{c}[{lev}]" for lev in levels]
    return np.column_stack(cols), names


def design_rank_ok(X: np.ndarray) -> bool:
    return int(np.linalg.matrix_rank(X)) == X.shape[1]


def fit(df: pd.DataFrame, outcome: str, teams: list[str], context=CONTEXT_TERMS, opponent: bool = True,
        extra: dict | None = None) -> tuple[pd.Series, pd.Series]:
    """OLS fit. Returns (team effects for all teams, all coefficients). Raises on missing values or
    a rank-deficient design (unidentifiable effects)."""
    cols = [outcome, "team", *(["opponent"] if opponent else []), *context, *(extra or {})]
    if df[cols].isna().any().any():
        raise ValueError(f"missing values in {[c for c in cols if df[c].isna().any()]}: not imputed")
    X, names = design(df, teams, context, opponent, extra)
    if not design_rank_ok(X):
        raise ValueError("design is rank deficient: effects not identifiable on this data")
    beta, *_ = np.linalg.lstsq(X, df[outcome].to_numpy(float), rcond=None)
    coef = pd.Series(beta, index=names)
    t = coef[[f"team[{x}]" for x in teams[:-1]]].to_numpy()
    effects = pd.Series(np.append(t, -t.sum()), index=teams, name=outcome)
    return effects, coef


def raw_effects(df: pd.DataFrame, outcome: str, teams: list[str]) -> pd.Series:
    """Unadjusted team effects in the same coding (team-only model)."""
    return fit(df, outcome, teams, context=(), opponent=False)[0]


def match_bootstrap(df: pd.DataFrame, statistic, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> pd.DataFrame:
    """Recompute ``statistic(sample) -> pd.Series`` on resamples of whole matches (with replacement).
    A match drawn twice contributes all of its possessions twice."""
    groups = {m: g for m, g in df.groupby("match_id", sort=True)}
    ids = np.array(sorted(groups))
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        draw = rng.choice(ids, size=len(ids), replace=True)
        out.append(statistic(pd.concat([groups[m] for m in draw], ignore_index=True)))
    return pd.DataFrame(out)


def interval(point: pd.Series, boots: pd.DataFrame, level: float = 0.95) -> pd.DataFrame:
    a = (1 - level) / 2
    return pd.DataFrame({"estimate": point, "lo": boots.quantile(a), "hi": boots.quantile(1 - a)})


def icc_team(df: pd.DataFrame, value: str) -> dict:
    """ICC(1) of team on team-match means of ``value``: share of the variance of team-match means that
    lies between teams (one-way random-effects ANOVA, unequal group sizes)."""
    tm = df.groupby(["team", "match_id"])[value].mean().reset_index()
    g = tm.groupby("team")[value]
    n_i, k = g.size().to_numpy(float), g.ngroups
    N = n_i.sum()
    grand = tm[value].mean()
    msb = (n_i * (g.mean().to_numpy() - grand) ** 2).sum() / (k - 1)
    msw = ((tm[value] - g.transform("mean")) ** 2).sum() / (N - k)
    n0 = (N - (n_i ** 2).sum() / N) / (k - 1)
    icc = (msb - msw) / (msb + (n0 - 1) * msw)
    return {"icc": float(icc), "team_matches": int(N), "teams": int(k), "msb": float(msb), "msw": float(msw)}


def residualize_context(df: pd.DataFrame, outcome: str, teams: list[str]) -> pd.Series:
    """Outcome minus the fitted context and opponent terms (team terms kept out of the subtraction), so
    that team-match means of the result are context-adjusted."""
    _, coef = fit(df, outcome, teams)
    X, names = design(df, teams)
    keep = np.array([not n.startswith("team[") for n in names])
    keep[0] = False                                                       # keep the intercept in
    return df[outcome] - X[:, keep] @ coef.to_numpy()[keep]


def replication(a: pd.Series, b: pd.Series) -> dict:
    """Agreement of two sets of team effects (same teams): Pearson and Spearman correlation."""
    a, b = a.align(b, join="inner")
    return {"pearson": float(np.corrcoef(a, b)[0, 1]), "spearman": float(a.rank().corr(b.rank())), "teams": len(a)}


# Confirmatory analysis on the final test matches (fixed before any team-level result was computed):
CONFIRMATORY = {
    "outcome": "path_directness",
    "model": "fit(): team + opponent (sum-to-zero) + game_state + minute_window + is_home + numbers",
    "replication": "Pearson r between adjusted team effects from training matches and from test matches, "
                   "95% interval from a joint match bootstrap; compared with the split-half reliability "
                   "of training matches (noise ceiling)",
    "arsenal": "adjusted Arsenal effect estimated on test matches only, 95% match-bootstrap interval",
    "test_runs": "once, after this plan and the development results are committed",
}


def bootstrap_fit(df: pd.DataFrame, outcome: str, teams: list[str], context=CONTEXT_TERMS, opponent: bool = True,
                  extra: dict | None = None, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> tuple[pd.DataFrame, int]:
    """Match bootstrap of :func:`fit`, fast: the design matrix is built once and whole matches' rows are
    resampled. Returns (one row of coefficients + team effects per resample, number of rank-deficient
    resamples, which are dropped). Same resampling as :func:`match_bootstrap` with the same seed."""
    cols = [outcome, "team", *(["opponent"] if opponent else []), *context, *(extra or {})]
    if df[cols].isna().any().any():
        raise ValueError("missing values: not imputed")
    X, names = design(df, teams, context, opponent, extra)
    y = df[outcome].to_numpy(float)
    order = df["match_id"].to_numpy()
    rows = {m: np.flatnonzero(order == m) for m in np.unique(order)}
    ids = np.array(sorted(rows))
    rng = np.random.default_rng(seed)
    team_cols = [names.index(f"team[{t}]") for t in teams[:-1]]
    out, deficient = [], 0
    for _ in range(n_boot):
        idx = np.concatenate([rows[m] for m in rng.choice(ids, size=len(ids), replace=True)])
        Xb = X[idx]
        if not design_rank_ok(Xb):
            deficient += 1
            continue
        beta, *_ = np.linalg.lstsq(Xb, y[idx], rcond=None)
        t = beta[team_cols]
        out.append(np.concatenate([beta, np.append(t, -t.sum())]))
    return pd.DataFrame(out, columns=names + [f"effect[{t}]" for t in teams]), deficient
