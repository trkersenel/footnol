"""Descriptive comparisons and baseline-vs-extended models for regain context (Day 6).

Unit of observation: a possession; unit of independence: a match (all intervals resample matches).
The baseline model is Day 5's (team_effects.fit); the extended model adds regain type and regain zone
as categorical terms. Models are fitted on training matches and compared on held-out matches by
out-of-sample R^2 / MSE. Associations only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from footnol.analytics import team_effects as te

OUTCOMES = {
    "path_directness": "path directness (net progression / path length)",
    "path_net_progression": "net forward progression (yd)",
    "vertical_speed": "net progression per second (yd/s)",
    "forward_pass_ratio": "forward-pass ratio",
    "duration_s": "duration (s)",
    "n_passes": "pass attempts",
    "progression_per_pass": "net progression per pass (yd)",
    "reached_attacking_third": "reached the attacking third",
    "entered_final_third": "entered the final third from outside",
    "has_shot": "contains a shot",
}
MIN_GROUP = 100              # groups below this are flagged, not compared
INTERACTION_MIN_CELL = 200   # training possessions per type x zone cell before an interaction is tried
REFERENCE = {"regain_type": "ball_recovery", "regain_third": "defensive"}


def _match_ratio_ci(df: pd.DataFrame, value: str, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    """Interval for a possession-level mean by resampling matches (ratio of resampled sums)."""
    g = df.groupby("match_id")[value].agg(["sum", "count"])
    if len(g) < 2:
        return np.nan, np.nan
    draws = rng.integers(0, len(g), size=(n_boot, len(g)))
    m = g["sum"].to_numpy(float)[draws].sum(axis=1) / g["count"].to_numpy(float)[draws].sum(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def group_summary(df: pd.DataFrame, by: list[str] | str, n_boot: int = 1000, seed: int = te.BOOT_SEED,
                  means=("path_directness", "path_net_progression", "vertical_speed", "forward_pass_ratio",
                         "reached_attacking_third", "entered_final_third", "has_shot")) -> pd.DataFrame:
    """Per group: possessions, matches, teams, medians of duration and passes, means (with 95% match-bootstrap
    intervals) of the listed outcomes; ``small`` marks groups under MIN_GROUP possessions."""
    by = [by] if isinstance(by, str) else list(by)
    if df.empty:
        raise ValueError("empty input")
    rng = np.random.default_rng(seed)
    rows = []
    for key, g in df.groupby(by, sort=True, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        r = dict(zip(by, key, strict=True))
        r.update(possessions=len(g), matches=g["match_id"].nunique(), teams=g["team"].nunique(),
                 median_duration_s=float(g["duration_s"].median()), median_passes=float(g["n_passes"].median()),
                 small=len(g) < MIN_GROUP)
        for v in means:
            x = g[v].astype(float)
            r[v] = float(x.mean())
            r[f"{v}_lo"], r[f"{v}_hi"] = _match_ratio_ci(g.assign(**{v: x}), v, n_boot, rng) if not r["small"] else (np.nan, np.nan)
        rows.append(r)
    out = pd.DataFrame(rows)
    out["share"] = out["possessions"] / len(df)
    return out


def _design_split(train: pd.DataFrame, held: pd.DataFrame, teams, extra: dict | None):
    both = pd.concat([train, held], ignore_index=True)
    X, names = te.design(both, teams, extra=extra)
    Xtr, Xho = X[: len(train)], X[len(train):]
    if not te.design_rank_ok(Xtr):
        raise ValueError("training design is rank deficient (sparse category?)")
    present = Xtr.any(axis=0)
    if not present.all():
        raise ValueError(f"levels absent from training: {[n for n, p in zip(names, present, strict=True) if not p]}")
    return Xtr, Xho, names


def compare_models(train: pd.DataFrame, held: pd.DataFrame, outcome: str, teams: list[str],
                   extended: dict, n_boot: int = 1000, seed: int = te.BOOT_SEED) -> dict:
    """Baseline (Day 5) vs baseline + ``extended`` terms ({column: reference}). Both fitted on ``train``,
    scored on ``held``: R^2 (vs the held-out mean) and MSE, and the R^2 gain with a 95% interval from
    resampling held-out matches (models fixed). Also in-sample R^2 on training."""
    cols = [outcome, "team", "opponent", *te.CONTEXT_TERMS, *extended]
    for d in (train, held):
        if d[cols].isna().any().any():
            raise ValueError("missing values in model columns: not imputed")
    res = {}
    preds = {}
    for name, extra in (("baseline", None), ("extended", extended)):
        Xtr, Xho, names = _design_split(train, held, teams, extra)
        y = train[outcome].to_numpy(float)
        beta, *_ = np.linalg.lstsq(Xtr, y, rcond=None)
        fit_tr = Xtr @ beta
        res[f"{name}_r2_train"] = float(1 - ((y - fit_tr) ** 2).sum() / ((y - y.mean()) ** 2).sum())
        res[f"{name}_columns"] = len(names)
        res[f"{name}_condition_number"] = float(np.linalg.cond(Xtr))
        preds[name] = Xho @ beta
    yh = held[outcome].to_numpy(float)
    sst = ((yh - yh.mean()) ** 2).sum()
    for name, p in preds.items():
        res[f"{name}_mse_held"] = float(((yh - p) ** 2).mean())
        res[f"{name}_r2_held"] = float(1 - ((yh - p) ** 2).sum() / sst)
    res["r2_gain_held"] = res["extended_r2_held"] - res["baseline_r2_held"]
    e_b, e_x = (yh - preds["baseline"]) ** 2, (yh - preds["extended"]) ** 2
    m = held["match_id"].to_numpy()
    ids = np.unique(m)
    idx = {k: np.flatnonzero(m == k) for k in ids}
    rng = np.random.default_rng(seed)
    gains = []
    for _ in range(n_boot):
        rows = np.concatenate([idx[k] for k in rng.choice(ids, size=len(ids), replace=True)])
        y_b = yh[rows]
        s = ((y_b - y_b.mean()) ** 2).sum()
        gains.append((e_b[rows].sum() - e_x[rows].sum()) / s)
    res["r2_gain_held_lo"], res["r2_gain_held_hi"] = float(np.quantile(gains, 0.025)), float(np.quantile(gains, 0.975))
    res["held_possessions"], res["held_matches"] = len(held), len(ids)
    return res


def term_effects(df: pd.DataFrame, outcome: str, teams: list[str], extended: dict, n_boot: int = 1000,
                 seed: int = te.BOOT_SEED) -> pd.DataFrame:
    """Coefficients of the extended terms (difference from the reference level, other terms fixed) with
    95% match-bootstrap intervals, and the possessions behind each level."""
    _, coef = te.fit(df, outcome, teams, extra=extended)
    boots, deficient = te.bootstrap_fit(df, outcome, teams, extra=extended, n_boot=n_boot, seed=seed)
    rows = []
    for col, ref in extended.items():
        for name in [n for n in coef.index if n.startswith(f"{col}[")]:
            level = name[len(col) + 1:-1]
            rows.append({"term": col, "level": level, "reference": ref, "estimate": coef[name],
                         "lo": boots[name].quantile(0.025), "hi": boots[name].quantile(0.975),
                         "possessions": int((df[col].astype(str) == level).sum())})
        rows.append({"term": col, "level": str(ref), "reference": ref, "estimate": 0.0, "lo": 0.0, "hi": 0.0,
                     "possessions": int((df[col].astype(str) == str(ref)).sum())})
    out = pd.DataFrame(rows)
    out.attrs["bootstrap_deficient"] = deficient
    return out


def interaction_cells(train: pd.DataFrame, a: str = "regain_type", b: str = "regain_third") -> pd.DataFrame:
    return pd.crosstab(train[a], train[b])


def interaction_supported(train: pd.DataFrame, a: str = "regain_type", b: str = "regain_third",
                          min_cell: int = INTERACTION_MIN_CELL) -> bool:
    return bool((interaction_cells(train, a, b).to_numpy() >= min_cell).all())


def leave_one_team_out(df: pd.DataFrame, outcome: str, teams: list[str], extended: dict, term: str) -> pd.DataFrame:
    """Extended-term coefficients refitted without each team's matches (does one team drive them?)."""
    rows = []
    for t in teams:
        keep = ~df["match_id"].isin(df.loc[df["team"] == t, "match_id"].unique())
        sub = df[keep]
        rest = [x for x in teams if x in set(sub["team"])]
        _, coef = te.fit(sub, outcome, rest, extra=extended)
        rows.append({"left_out": t, **coef[[n for n in coef.index if n.startswith(f"{term}[")]].to_dict()})
    return pd.DataFrame(rows).set_index("left_out")


def subset_effects(df: pd.DataFrame, outcome: str, terms: dict, n_boot: int = 1000,
                   seed: int = te.BOOT_SEED) -> pd.DataFrame:
    """OLS with treatment-coded ``terms`` ({column: reference}) on a subset where team effects are
    undefined (e.g. one team's possessions), with 95% match-bootstrap intervals."""
    if df[[outcome, *terms]].isna().any().any():
        raise ValueError("missing values: not imputed")
    cols, names = [np.ones(len(df))], ["intercept"]
    for c, ref in terms.items():
        X, levels = te._treatment(df[c], ref)
        cols.append(X)
        names += [f"{c}[{lev}]" for lev in levels]
    X = np.column_stack(cols)
    if not te.design_rank_ok(X):
        raise ValueError("rank deficient design on this subset")
    y = df[outcome].to_numpy(float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    m = df["match_id"].to_numpy()
    ids = np.unique(m)
    idx = {k: np.flatnonzero(m == k) for k in ids}
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        rows = np.concatenate([idx[k] for k in rng.choice(ids, size=len(ids), replace=True)])
        if te.design_rank_ok(X[rows]):
            boots.append(np.linalg.lstsq(X[rows], y[rows], rcond=None)[0])
    if len(boots) < 0.9 * n_boot:     # e.g. 19 opponent dummies on 38 matches: most resamples lose a level
        raise ValueError(f"only {len(boots)} of {n_boot} bootstrap designs are full rank: too many terms for this subset")
    b = np.array(boots)
    return pd.DataFrame({"estimate": beta, "lo": np.quantile(b, 0.025, axis=0), "hi": np.quantile(b, 0.975, axis=0)},
                        index=names).assign(resamples=len(b))
